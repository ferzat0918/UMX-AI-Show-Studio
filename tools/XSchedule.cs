// xSchedule is an independent player. Only local DDP packets are accepted here.
// The existing UMX sender owns the physical Art-Net interface, LUTs and ArtSync.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Xml;

namespace UmxLiveShowAgent {
    static class XSequence {
        public const int StepMs = 30;
        public const int Channels = 17836;
        // Private frame marker, 0-based index, and complement. Never sent to a fixture.
        public const int Stride = Channels + 12;
        public const uint Marker = 0x31584D55; // UMX1
        public static readonly ushort[] Wires = {
            3, 6, 9, 12, 13, 15, 16, 18, 19, 20, 21, 22, 23, 27, 30, 33,
            48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
            64, 65, 66, 67, 68, 69, 70, 71
        };
        public static readonly int[] Lengths = Array.ConvertAll(Wires, LiveEngine.WireLength);
        internal const int HeaderLength = 32;
        public static void ReadAt(BinaryReader reader, int index, byte[] pixels) {
            var stream = reader.BaseStream;
            stream.Position = HeaderLength + (long)Stride * index;
            ReadFrame(stream, pixels);
            if (reader.ReadUInt32() != Marker || reader.ReadInt32() != index || reader.ReadInt32() != ~index)
                throw new InvalidDataException("Invalid indexed FSEQ frame");
        }

        public static string Digest(string path) {
            using (var hash = SHA256.Create())
            using (var stream = File.OpenRead(path))
                return BitConverter.ToString(hash.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
        }

        private static void ReadFrame(Stream input, byte[] buffer) {
            int pos = 0;
            while (pos < buffer.Length) {
                int n = input.Read(buffer, pos, buffer.Length - pos);
                if (n <= 0) throw new InvalidDataException("Truncated UMX frame");
                pos += n;
            }
        }

        // Keep only two source frames in RAM. Output time i * 30ms corresponds to
        // source frame i * 9/5 at 60fps. Interpolate RGBW before applying live LUTs.
        internal static int Write(Stream input, Stream output, Func<bool> cancelled) {
            var reader = new BinaryReader(input);
            if (Encoding.ASCII.GetString(reader.ReadBytes(8)) != "UMXART01" ||
                reader.ReadInt32() != 60 || reader.ReadInt32() != Wires.Length)
                throw new InvalidDataException("Expected 60fps UMXART01 with 40 universes");
            int sourceCount = reader.ReadInt32();
            if (sourceCount < 1 || sourceCount > 60 * 3600)
                throw new InvalidDataException("Invalid source frame count");
            int width = 0;
            for (int u = 0; u < Wires.Length; u++) {
                if (reader.ReadUInt16() != Wires[u]) throw new InvalidDataException("Unexpected wire universe at " + u);
                width += Lengths[u];
            }
            if (width != Channels) throw new InvalidDataException("Invalid ceiling patch");
            int count = (sourceCount * 5 + 8) / 9;
            var writer = new BinaryWriter(output);
            writer.Write(Encoding.ASCII.GetBytes("PSEQ"));
            writer.Write((ushort)HeaderLength);
            writer.Write((byte)0);
            writer.Write((byte)2);
            writer.Write((ushort)HeaderLength);
            writer.Write(Stride);
            writer.Write(count);
            writer.Write((byte)StepMs);
            writer.Write(new byte[5]); // uncompressed FSEQ v2, no sparse ranges
            writer.Write(DateTime.UtcNow.Ticks);
            var left = new byte[Wires.Length * 512];
            var right = new byte[left.Length];
            var frame = new byte[Channels];
            int cursor = -1;
            for (int i = 0; i < count; i++) {
                if ((i & 63) == 0 && cancelled()) throw new OperationCanceledException("Play cancelled");
                int first = i * 9 / 5;
                int rem = i * 9 % 5;
                while (cursor < Math.Min(sourceCount - 1, first + 1)) {
                    var temp = left;
                    left = right;
                    right = temp;
                    ReadFrame(input, right);
                    cursor++;
                }
                byte[] a = first == cursor ? right : left;
                int dst = 0;
                for (int u = 0; u < Wires.Length; u++) {
                    int start = u * 512, len = Lengths[u];
                    if (rem == 0) {
                        Buffer.BlockCopy(a, start, frame, dst, len);
                        dst += len;
                    } else {
                        for (int k = start; k < start + len; k++)
                            frame[dst++] = (byte)((a[k] * (5 - rem) + right[k] * rem + 2) / 5);
                    }
                }
                writer.Write(frame);
                writer.Write(Marker);
                writer.Write(i);
                writer.Write(~i);
            }
            while (++cursor < sourceCount) ReadFrame(input, right);
            if (input.ReadByte() != -1) throw new InvalidDataException("Unexpected trailing UMX data");
            writer.Flush();
            return count;
        }

        public static string Prepare(string source, string hash, Func<bool> cancelled, out int count) {
            string dest = Path.Combine(Path.GetDirectoryName(source), "umx-30ms-v1.fseq");
            string sidecar = dest + ".sha256";
            if (File.Exists(dest) && File.Exists(sidecar)) {
                string[] lines = File.ReadAllLines(sidecar);
                if (lines.Length == 3 && lines[0] == hash && int.TryParse(lines[1], out count) &&
                    count > 0 && new FileInfo(dest).Length == HeaderLength + (long)count * Stride &&
                    Digest(dest) == lines[2]) return dest;
            }
            string temp = dest + ".new";
            try {
                using (var fs = File.OpenRead(source))
                using (var sourceData = new GZipStream(fs, CompressionMode.Decompress))
                using (var output = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None, 131072))
                    count = Write(sourceData, output, cancelled);
                if (cancelled()) throw new OperationCanceledException("Play cancelled");
                if (File.Exists(dest)) File.Replace(temp, dest, null);
                else File.Move(temp, dest);
                File.WriteAllLines(sidecar, new string[] { hash, count.ToString(), Digest(dest) });
                return dest;
            } finally {
                if (File.Exists(temp)) File.Delete(temp);
            }
        }
    }

    // Bound lifetime: a crash or restart of the UMX agent must also stop the audio.
    sealed class PlayerJob : IDisposable {
        [DllImport("kernel32.dll", SetLastError=true)]
        private static extern IntPtr CreateJobObject(IntPtr attributes, string name);
        [DllImport("kernel32.dll", SetLastError=true)]
        private static extern bool SetInformationJobObject(IntPtr job, int type, IntPtr info, uint size);
        [DllImport("kernel32.dll", SetLastError=true)]
        private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
        [DllImport("kernel32.dll")]
        private static extern bool CloseHandle(IntPtr handle);
        private IntPtr handle;

        public PlayerJob() {
            if (IntPtr.Size != 8) throw new PlatformNotSupportedException("x64 is required");
            handle = CreateJobObject(IntPtr.Zero, null);
            if (handle == IntPtr.Zero) throw new System.ComponentModel.Win32Exception();
            var flags = new byte[144]; // x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION
            Buffer.BlockCopy(BitConverter.GetBytes(0x2000), 0, flags, 16, 4); // KILL_ON_JOB_CLOSE
            IntPtr info = Marshal.AllocHGlobal(flags.Length);
            try {
                Marshal.Copy(flags, 0, info, flags.Length);
                if (!SetInformationJobObject(handle, 9, info, (uint)flags.Length))
                    throw new System.ComponentModel.Win32Exception();
            } catch { Dispose(); throw; }
            finally { Marshal.FreeHGlobal(info); }
        }

        public void Own(Process child) {
            if (!AssignProcessToJobObject(handle, child.Handle)) throw new System.ComponentModel.Win32Exception();
        }

        public void Dispose() {
            if (handle != IntPtr.Zero) CloseHandle(handle);
            handle = IntPtr.Zero;
        }
    }

    sealed class XSchedulePlayer : IDisposable {
        private static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
        internal static readonly string Executable = Path.Combine(Root, @"xSchedule\2026.09\xSchedule.exe");
        private static readonly string[] Required = {
            "xSchedule.exe", "SDL2.dll", "avcodec-62.dll", "avformat-62.dll", "avutil-60.dll",
            "avfilter-11.dll", "swresample-6.dll", "swscale-9.dll", "libcurl.dll"
        };
        internal static bool Available {
            get {
                string directory = Path.GetDirectoryName(Executable);
                foreach (string file in Required)
                    if (!File.Exists(Path.Combine(directory, file))) return false;
                return true;
            }
        }
        private readonly string show = Path.Combine(Root, "xs-show");
        private readonly JavaScriptSerializer json = new JavaScriptSerializer();
        private readonly byte[] packet = new byte[1500];
        private readonly Stopwatch elapsed = new Stopwatch();
        private readonly string password = Guid.NewGuid().ToString("N");
        private string endpoint;
        private BinaryReader frames;
        private LiveNetwork.PlayerApiGuard apiGuard;
        private Process child;
        private PlayerJob job;
        private Socket socket;
        private bool loggedIn;
        private int seekIndex = -1;
        private long lastFrame, lastCheck, lastProgress;
        private int lastIndex = -1;
        internal int Corrected { get; private set; }
        internal readonly XFrame Frame;
        internal readonly int Count;
        internal string Version = "";
#if XS_OFFLINE
        internal void EndTestProcess() { job.Dispose(); }
#endif
        internal XSchedulePlayer(int count) {
            Count = count;
            Frame = new XFrame(count);
        }

        private void WriteShow(int port, string sequence, string audio) {
            Directory.CreateDirectory(show);
            // DDP on localhost is the ONLY xSchedule output. No Art-Net, sync broadcast,
            // playlists on a timer, background or idle output are configured.
            string network = "<Networks><Controller Type=\"Ethernet\" Name=\"UMX\" Id=\"1\" " +
                "Protocol=\"DDP\" IP=\"127.0.0.1\" ForceLocalIP=\"127.0.0.1\" ActiveState=\"Active\" " +
                "AutoLayout=\"0\" AutoSize=\"0\" Monitor=\"0\" SuppressDuplicates=\"0\">" +
                "<network NetworkType=\"DDP\" ComPort=\"127.0.0.1\" BaudRate=\"1\" MaxChannels=\"" +
                XSequence.Stride + "\" ChannelsPerPacket=\"1440\" KeepChannelNumbers=\"0\" " +
                "Enabled=\"Yes\" SuppressDuplicates=\"No\" /></Controller></Networks>";
#if XS_OFFLINE
            // Leave the Studio player's 127.0.0.1:4048 free during isolated tests.
            network = network.Replace("127.0.0.1", "127.0.0.2");
#endif
            File.WriteAllText(Path.Combine(show, "xlights_networks.xml"), network);
            using (XmlWriter x = XmlWriter.Create(Path.Combine(show, "xlights.xschedule"))) {
                x.WriteStartElement("xSchedule");
                x.WriteStartElement("Options");
                x.WriteAttributeString("WebServerPort", port.ToString());
                x.WriteAttributeString("Password", password);
                x.WriteAttributeString("PasswordTimeout", "1440");
                x.WriteAttributeString("APIOnly", "TRUE");
                x.WriteAttributeString("AllowUnauth", "FALSE");
                x.WriteAttributeString("Sync", "FALSE");
                x.WriteAttributeString("RemoteAcceptableJitter", "0");
                x.WriteAttributeString("MinimiseUIUpdates", "TRUE");
                x.WriteAttributeString("SendOffWhenNotRunning", "FALSE");
                x.WriteEndElement();
                x.WriteStartElement("PlayList");
                x.WriteAttributeString("Name", "UMX");
                x.WriteStartElement("PlayListStep");
                x.WriteAttributeString("Name", "Show");
                x.WriteStartElement("PLIFSEQ");
                x.WriteAttributeString("FSEQFile", sequence);
                x.WriteAttributeString("AudioFile", audio);
                x.WriteAttributeString("ApplyMethod", "0");
                x.WriteEndElement();
                x.WriteEndElement();
                x.WriteEndElement();
                x.WriteEndElement();
            }
        }

        private Dictionary<string, object> Request(string query, int timeout) {
            var req = (HttpWebRequest)WebRequest.Create(endpoint + query);
            req.Proxy = null;
            req.AllowAutoRedirect = false;
            req.Timeout = timeout;
            req.ReadWriteTimeout = timeout;
            req.KeepAlive = false;
            using (var response = req.GetResponse())
            using (var stream = new StreamReader(response.GetResponseStream()))
                return json.Deserialize<Dictionary<string, object>>(stream.ReadToEnd());
        }

        private static string Field(Dictionary<string, object> data, string key) {
            object value;
            return data != null && data.TryGetValue(key, out value) ? Convert.ToString(value) : "";
        }

        private Dictionary<string, object> Query(int timeout) {
            return Request("xScheduleQuery?Query=GetPlayingStatus", timeout);
        }

        private void Command(string action, string args, int timeout) {
            var result = Request("xScheduleCommand?Command=" + Uri.EscapeDataString(action) +
                "&Parameters=" + Uri.EscapeDataString(args), timeout);
            if (Field(result, "result") != "ok")
                throw new IOException("xSchedule: " + action + " failed. " + Field(result, "message"));
        }

        public void Prepare(string sequence, string audio, double startSec, Func<bool> cancelled) {
            if (!Available) throw new FileNotFoundException("xSchedule 2026.09 or a required library is missing");
            if (!File.Exists(sequence) || !File.Exists(audio)) throw new FileNotFoundException("Missing FSEQ or audio");
            frames = new BinaryReader(File.OpenRead(sequence));
            socket = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
            socket.ExclusiveAddressUse = true;
            socket.ReceiveBufferSize = 1024 * 1024;
#if XS_OFFLINE
            socket.Bind(new IPEndPoint(IPAddress.Parse("127.0.0.2"), 4048));
#else
            socket.Bind(new IPEndPoint(IPAddress.Loopback, 4048));
#endif
            int port;
            var reservation = new TcpListener(IPAddress.Loopback, 0);
            reservation.Start();
            try {
                port = ((IPEndPoint)reservation.LocalEndpoint).Port;
                apiGuard = new LiveNetwork.PlayerApiGuard(Executable, port);
            }
            finally { reservation.Stop(); }
            endpoint = "http://127.0.0.1:" + port + "/";
            WriteShow(port, sequence, audio);
            var info = new ProcessStartInfo(Executable, "-x -s \"" + show + "\"");
            info.WorkingDirectory = Path.GetDirectoryName(Executable);
            info.UseShellExecute = false;
            // Keep this managed instance independent of any desktop xSchedule show,
            // cached sync mode, update prompts or user plugins.
            string profile = Path.Combine(show, "profile");
            string settings = Path.Combine(profile, "xSchedule");
            Directory.CreateDirectory(settings);
            File.WriteAllText(Path.Combine(settings, "settings.json"), "{\"xsCheckForUpdates\":false}");
            info.EnvironmentVariables["APPDATA"] = profile;
            info.WindowStyle = ProcessWindowStyle.Minimized;
            info.CreateNoWindow = true;
#if XS_OFFLINE
            info.EnvironmentVariables["SDL_AUDIODRIVER"] = "dummy";
#endif
            job = new PlayerJob();
            child = Process.Start(info);
            job.Own(child);
            elapsed.Start();
            while (true) {
                if (cancelled()) throw new OperationCanceledException("Play cancelled");
                if (child.HasExited) throw new IOException("xSchedule exited during startup: " + child.ExitCode);
                if (elapsed.ElapsedMilliseconds > 14000) throw new TimeoutException("xSchedule API startup timed out");
                try {
                    var auth = Query(600);
                    if (Field(auth, "result") != "not logged in" || Field(auth, "ip") != "127.0.0.1")
                        throw new IOException("Unexpected xSchedule API session");
                    break;
                } catch (WebException) { Thread.Sleep(90); }
            }
            // xSchedule authenticates the local session with MD5(client IP + its own
            // one-time password). Never include either in logs, status, or errors.
            string credential;
            using (var md5 = MD5.Create())
                credential = BitConverter.ToString(md5.ComputeHash(Encoding.ASCII.GetBytes("127.0.0.1" + password)))
                    .Replace("-", "").ToLowerInvariant();
            if (Field(Request("xScheduleLogin?Credential=" + credential, 1500), "result") != "ok")
                throw new IOException("xSchedule login failed");
            loggedIn = true;
            var status = Query(1500);
            Version = Field(status, "version");
            if (Field(status, "status") != "idle" || Field(status, "passwordset") != "true" ||
                !Version.StartsWith("2026.09", StringComparison.Ordinal))
                throw new IOException("xSchedule is not ready");
            if (cancelled()) throw new OperationCanceledException("Play cancelled");
            // Silence only the new xSchedule mixer. The system volume is untouched.
            // Prove that playback advances before acquiring the real output, then
            // park both the audio cursor and exact first image at the requested cue.
            Command("Set volume to", "0", 1200);
            if (Field(Query(1000), "volume") != "0") throw new IOException("xSchedule warm-up mute failed");
            Command("Play specified playlist", "UMX", 6000);
            // The player can repeat frame 0 while the audio device is warming up.
            // Keep control with MADRIX until the timeline actually advances.
            long deadline = elapsed.ElapsedMilliseconds + 4500;
#if XS_OFFLINE
            long sample = 0;
#endif
            while (true) {
                if (cancelled()) throw new OperationCanceledException("Play cancelled");
                if (Receive(10000) && (Frame.Index > 0 || Count == 1)) break;
#if XS_OFFLINE
                if (elapsed.ElapsedMilliseconds >= sample) {
                    var observation = Query(1000);
                    Console.WriteLine("Warm-up t={0}ms, step={1}ms, duration={2}ms, DDP={3}",
                        elapsed.ElapsedMilliseconds, Field(observation, "positionms"),
                        Field(observation, "lengthms"), Frame.Index);
                    sample = elapsed.ElapsedMilliseconds + 210;
                }
#endif
                if (child.HasExited || elapsed.ElapsedMilliseconds > deadline)
                    throw new IOException("xSchedule did not supply a progressing local DDP stream");
            }
            if (cancelled()) throw new OperationCanceledException("Play cancelled");
            Pause(true);
            Seek(startSec);
            Frame.Index = seekIndex;
            XSequence.ReadAt(frames, Frame.Index, Frame.Pixels);
            Command("Set volume to", "100", 1200);
            var armed = Query(1000);
            if (Field(armed, "status") != "paused" || Field(armed, "volume") != "100")
                throw new IOException("xSchedule could not prepare the first cue");
        }

        public void Begin() {
            // Align the first cue to the player's cadence. Some drivers keep
            // sending blank DDP while paused, others send nothing at all.
            DrainPaused(0);
            DrainPaused(35000);
            Pause(false);
            lastIndex = Frame.Index;
        }

        internal bool Receive(int waitUs) {
            if (!socket.Poll(waitUs, SelectMode.SelectRead)) return false;
            bool ready = false;
            // Skip a stale backlog only as whole frames. Never splice across updates.
            for (int i = 0; i < 128; i++) {
                int n = socket.Receive(packet);
                if (Frame.Accept(packet, n)) {
                    if (seekIndex < 0 || Math.Abs(Frame.Index - seekIndex) <= 3) {
                        lastFrame = elapsed.ElapsedMilliseconds;
                        if (Frame.Index != lastIndex) lastProgress = lastFrame;
                        lastIndex = Frame.Index;
                        seekIndex = -1;
                        ready = true;
                    }
                }
                if (socket.Available == 0) break;
            }
            return ready;
        }

        public void DrainPaused(int waitUs) {
            // Paused xSchedule may emit zero-filled idle data. Keep the held
            // FSEQ image, discard this traffic and start the next frame cleanly.
            if (socket.Poll(waitUs, SelectMode.SelectRead)) {
                for (int i = 0; i < 1024 && socket.Available > 0; i++) socket.Receive(packet);
            }
            Frame.ResetAssembly();
        }

        public void Pause(bool pause) {
            if (!pause) DrainPaused(0);
            Command("Pause", "", 1500);
            if (Field(Query(1200), "status") != (pause ? "paused" : "playing"))
                throw new IOException("xSchedule pause state mismatch");
            lastProgress = lastFrame = elapsed.ElapsedMilliseconds;
        }

        public void Seek(double sec) {
            var status = Query(1000);
            bool resume = Field(status, "status") == "playing";
            if (resume) Pause(true);
            status = Query(1000);
            int at = Int32.Parse(Field(status, "positionms"));
            int length = Int32.Parse(Field(status, "lengthms"));
            int target = Math.Max(0, Math.Min(length - 100, (int)Math.Round(sec * 1000)));
            seekIndex = target / XSequence.StepMs;
            target = seekIndex * XSequence.StepMs;
            // 2026.09 uses a one-frame adjustment for a forward "Set step position ms".
            // Advance by whole seconds while paused, then position precisely backwards.
            if (target > at)
                Command("Add n Seconds To Current Step Position", ((target - at + 999) / 1000).ToString(), 1200);
            Command("Set step position ms", target.ToString(), 1200);
            int actual = Int32.Parse(Field(Query(1000), "positionms"));
            if (Math.Abs(actual - target) >= XSequence.StepMs)
                throw new IOException("xSchedule seek did not reach the requested position");
            // Remove pre-seek datagrams while the transport is still paused.
            DrainPaused(0);
            if (resume) Pause(false);
            lastProgress = lastFrame = elapsed.ElapsedMilliseconds;
        }

        // xSchedule owns every tick and the audio clock. An audio callback can
        // quantize successive 30 ms ticks to e.g. 3,3,5. Use the exact missing
        // FSEQ image only within one frame of that clock. Do not free-run during
        // stalls, synthesize intermediate effects, or chase lost time in a burst.
        internal int OutputFrame(int previous, bool pausedSeek, bool onTime) {
            int index = Frame.Index;
            if (pausedSeek) {
                if (seekIndex < 0) throw new InvalidOperationException("Missing FSEQ seek position");
                index = seekIndex;
            } else if (previous >= 0) {
                int expected = previous + 1;
                if (onTime && expected < Count && Math.Abs(index - expected) <= 1)
                    index = expected;
                else if (index < previous) index = previous;
            }
            if (index != Frame.Index || pausedSeek) {
                XSequence.ReadAt(frames, index, Frame.Pixels);
                if (!pausedSeek) Corrected++;
            }
            return index;
        }

        public bool Finished(bool paused) {
            if (child.HasExited) throw new IOException("xSchedule exited during playback");
            long now = elapsed.ElapsedMilliseconds;
            if (now - lastCheck < (paused ? 800 : 160)) return false;
            int idleThreshold = lastIndex >= Count - 2 ? 45 : 230;
            if (!paused && now - lastFrame < idleThreshold && now - lastProgress < 1200) return false;
            lastCheck = now;
            var state = Field(Query(1000), "status");
            if (state == "idle") return true;
            if (state != (paused ? "paused" : "playing") || (!paused && now - lastProgress >= 1200))
                throw new IOException("Lost xSchedule playback or its local DDP stream");
            return false;
        }

        public void Dispose() {
            try {
                if (loggedIn && child != null && !child.HasExited) {
                    try { Command("Stop all now", "", 600); } catch { }
                }
            } finally {
                if (job != null) job.Dispose();
                if (child != null) {
                    try { if (!child.WaitForExit(500)) child.Kill(); } catch { }
                    child.Dispose();
                }
                if (socket != null) socket.Close();
                if (frames != null) frames.Dispose();
                if (apiGuard != null) apiGuard.Dispose();
                try { File.Delete(Path.Combine(show, "xlights.xschedule")); } catch (IOException) { }
            }
        }
    }

    // DDP v1 display packets must be contiguous, sequence-ordered, and end with PUSH.
    // Only a fully assembled frame with our marker can reach the Art-Net sender.
    sealed class XFrame {
        private readonly int count;
        private int offset, nextSequence;
        private readonly byte[] pending = new byte[XSequence.Stride];
        internal readonly byte[] Pixels = new byte[XSequence.Channels];
        internal int Index = -1;
        internal int Rejected;

        internal XFrame(int totalFrames) { count = totalFrames; }
        internal void ResetAssembly() { offset = 0; }

        private bool Reject() {
            offset = 0;
            Rejected++;
            return false;
        }
        internal bool Accept(byte[] packet, int size) {
            if (size < 11 || size > packet.Length || (packet[0] & 0xfe) != 0x40 ||
                packet[2] != 0 || packet[3] != 1) return Reject();
            int sequence = packet[1] & 15;
            int start = packet[4] << 24 | packet[5] << 16 | packet[6] << 8 | packet[7];
            int len = packet[8] << 8 | packet[9];
            bool push = (packet[0] & 1) != 0;
            if (start == 0) {
                if (offset != 0) Rejected++;
                offset = 0;
            }
            if (sequence == 0 || start != offset || (offset > 0 && sequence != nextSequence) ||
                len != size - 10 || len > 1440 || offset + len > pending.Length ||
                push != (offset + len == pending.Length)) return Reject();
            Buffer.BlockCopy(packet, 10, pending, start, len);
            offset += len;
            nextSequence = sequence == 15 ? 1 : sequence + 1;
            if (!push) return false;
            offset = 0;
            int id = BitConverter.ToInt32(pending, XSequence.Channels + 4);
            if (BitConverter.ToUInt32(pending, XSequence.Channels) != XSequence.Marker ||
                id < 0 || id >= count || BitConverter.ToInt32(pending, XSequence.Channels + 8) != ~id)
                return Reject();
            Buffer.BlockCopy(pending, 0, Pixels, 0, Pixels.Length);
            Index = id;
            return true;
        }
    }
}
