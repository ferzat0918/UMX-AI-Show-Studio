#if XS_OFFLINE
// Stand-alone test program. No physical output, system audio or Art-Net handoff.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;

namespace UmxLiveShowAgent {
    class XScheduleSmoke {
        static void Check(bool ok, string message) {
            if (!ok) throw new Exception(message);
        }

        static byte[] Sample(int n) {
            var stream = new MemoryStream();
            var w = new BinaryWriter(stream);
            w.Write(Encoding.ASCII.GetBytes("UMXART01"));
            w.Write(60); w.Write(40); w.Write(n);
            foreach (ushort wire in XSequence.Wires) w.Write(wire);
            for (int i = 0; i < n; i++)
                for (int u = 0; u < 40; u++)
                    for (int j = 0; j < 512; j++)
                        w.Write((byte)((j + u * 7 + 3 * i) % 256));
            return stream.ToArray();
        }

        static void TestFormat() {
            byte[] source = Sample(61);
            var output = new MemoryStream();
            int count = XSequence.Write(new MemoryStream(source), output, () => false);
            byte[] b = output.ToArray();
            Check(count == 34 && b.Length == 32 + count * XSequence.Stride, "rate or length");
            Check(Encoding.ASCII.GetString(b, 0, 4) == "PSEQ" && b[7] == 2 && b[18] == 30, "header");
            for (int i = 0; i < count; i++) {
                double t = i * 0.03 * 60;
                int left = (int)t, right = Math.Min(60, left + 1);
                int pos = 32 + i * XSequence.Stride;
                for (int u = 0; u < 40; u++) {
                    for (int j = 0; j < XSequence.Lengths[u]; j++) {
                        int a = source[100 + (left * 40 + u) * 512 + j];
                        int c = source[100 + (right * 40 + u) * 512 + j];
                        Check(b[pos++] == Math.Round(a + (c - a) * (t - left)), "RGBW interpolation");
                    }
                }
                Check(BitConverter.ToInt32(b, pos + 4) == i, "frame marker");
            }
            foreach (int corrupt in new int[] {0, 8, 12, 20, 98, -1}) {
                byte[] bad = (byte[])source.Clone();
                if (corrupt >= 0) bad[corrupt] ^= 1;
                else Array.Resize(ref bad, bad.Length - 1);
                bool failed = false;
                try { XSequence.Write(new MemoryStream(bad), new MemoryStream(), () => false); }
                catch (InvalidDataException) { failed = true; }
                Check(failed, "bad header or short data accepted");
            }
            var f = new XFrame(count);
            for (int i = 0; i < 7; i++) {
                bool accepted = false;
                int seq = 10;
                for (int k = 0; k < XSequence.Stride; k += 1440) {
                    int len = Math.Min(1440, XSequence.Stride - k);
                    var p = new byte[len + 10];
                    p[0] = (byte)((k + len == XSequence.Stride) ? 0x41 : 0x40);
                    p[1] = (byte)seq;
                    p[3] = 1; p[6] = (byte)(k >> 8); p[7] = (byte)k;
                    p[8] = (byte)(len >> 8); p[9] = (byte)len;
                    seq = seq == 15 ? 1 : seq + 1;
                    Buffer.BlockCopy(b, 32 + i * XSequence.Stride + k, p, 10, len);
                    if (i == 1 && k == 1440) continue;
                    if (i == 2 && k == 2880) p[1] = 0;
                    if (i == 3 && k == 0) p[0] = 0x41;
                    if (i == 4 && p[0] == 0x41) p[p.Length - 1] ^= 1;
                    if (i == 5 && k == 0) p[9] ^= 1;
                    accepted |= f.Accept(p, p.Length);
                }
                Check(accepted == (i == 0 || i == 6), "damaged DDP frame or failed recovery");
                Check(f.Index == (i == 6 ? 6 : 0), "last good frame lost");
            }
            Console.WriteLine("PASS conversion, input validation, fragmented DDP and recovery");
        }

        // Always use digitally silent PCM, including for tests of a real lighting file.
        static void WriteSilence(string path, double seconds) {
            using (var file = File.Create(path))
            using (var w = new BinaryWriter(file)) {
                int size = checked((int)Math.Round(seconds * 44100) * 4);
                w.Write(Encoding.ASCII.GetBytes("RIFF")); w.Write(36 + size);
                w.Write(Encoding.ASCII.GetBytes("WAVEfmt ")); w.Write(16);
                w.Write((short)1); w.Write((short)2); w.Write(44100); w.Write(176400);
                w.Write((short)4); w.Write((short)16);
                w.Write(Encoding.ASCII.GetBytes("data")); w.Write(size); w.Write(new byte[size]);
            }
        }

        private static void Loopback(string file, int frames) {
            string silent = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "silence.wav");
            WriteSilence(silent, 14);
            var player = new XSchedulePlayer(frames);
            using (player) {
                player.Prepare(file, silent, 0, () => false);
                player.Begin();
                Console.WriteLine("First verified local frame {0}, xSchedule {1}", player.Frame.Index, player.Version);
                var clock = Stopwatch.StartNew();
                int previous = player.Frame.Index, repeats = 0, skipped = 0, received = 1;
                double last = 0;
                using (var log = new StreamWriter(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "xs-timing.csv"))) {
                    log.WriteLine("ms,output_frame,source_frame");
                    while (clock.ElapsedMilliseconds < 8000) {
                        if (!player.Receive(15000)) {
                            Check(!player.Finished(false), "ended early");
                            continue;
                        }
                        double now = clock.Elapsed.TotalMilliseconds;
                        int id = player.OutputFrame(previous, false, now - last < 45);
                        last = now;
                        log.WriteLine("{0:F3},{1},{2}", now, id, player.Frame.Index);
                        if (id == previous) repeats++;
                        if (id > previous + 1) skipped += id - previous - 1;
                        previous = id;
                        received++;
                    }
                }
                Console.WriteLine("8s: frames={0}, repeats={1}, skipped={2}, rejected={3}, corrected={4}",
                    received, repeats, skipped, player.Frame.Rejected, player.Corrected);
                Check(received > 225 && player.Frame.Rejected == 0, "DDP frame loss");
                player.Pause(true);
                player.Seek(10.68);
                Check(player.OutputFrame(-1, true, false) == 356, "paused forward seek failed");
                Thread.Sleep(300);
                player.Pause(false);
                var resumeUntil = clock.ElapsedMilliseconds + 1800;
                while (clock.ElapsedMilliseconds < resumeUntil && !player.Receive(15000)) { }
                Check(Math.Abs(player.Frame.Index - 356) <= 3, "forward seek changed on resume");
                player.Seek(3.0);
                var until = clock.ElapsedMilliseconds + 1800;
                while (clock.ElapsedMilliseconds < until && !player.Receive(15000)) { }
                Check(Math.Abs(player.Frame.Index - 100) <= 8, "seek failed");
                Console.WriteLine("PASS pause, continue and seek to 3s at frame " + player.Frame.Index);
            }
        }

        // Independently receive the actual datagrams, including the agent's LUTs,
        // non-contiguous universe mapping, sequence counters and ArtSync boundaries.
        sealed class Monitor : IDisposable {
            readonly ConcurrentQueue<Tuple<int,double,double>> pending = new ConcurrentQueue<Tuple<int,double,double>>();
            readonly Socket udp = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
            readonly BinaryReader fseq;
            readonly Thread reader;
            readonly string output;
            volatile bool closing;
            internal volatile int Received, Blackouts;
            internal volatile Exception Failure;

            internal Monitor(string file, string mode, LiveEngine engine) {
                fseq = new BinaryReader(File.OpenRead(file));
                output = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, mode.Substring(2) + "-frames.csv");
                udp.ExclusiveAddressUse = true;
                udp.ReceiveBufferSize = 4 * 1024 * 1024;
                udp.Bind(new IPEndPoint(IPAddress.Loopback, 56456));
                engine.TestOutput = (i,b,g) => pending.Enqueue(Tuple.Create(i,b,g));
                reader = new Thread(Collect);
                reader.IsBackground = true;
                reader.Start();
            }

            void Collect() {
                try {
                    var watch = Stopwatch.StartNew();
                    var packet = new byte[1024];
                    var pixels = new byte[XSequence.Channels];
                    var rgb = new byte[256];
                    var white = new byte[256];
                    double lastB = -1, lastG = -1, first = 0;
                    int wire = 0, pos = 0, seq = 0;
                    Tuple<int,double,double> frame = null;
                    using (var csv = new StreamWriter(output)) {
                        csv.WriteLine("ms,index,brightness,gamma,burst_ms");
                        while (!closing || udp.Available > 0) {
                            if (!udp.Poll(10000, SelectMode.SelectRead)) continue;
                            int n = udp.Receive(packet);
                            double now = watch.Elapsed.TotalMilliseconds;
                            Check(n >= 14 && Encoding.ASCII.GetString(packet, 0, 8) == "Art-Net\0" &&
                                packet[8] == 0 && packet[10] == 0 && packet[11] == 14, "Art-Net header");
                            if (packet[9] == 0x52) {
                                Check(n == 14 && wire == 40 && pos == XSequence.Channels, "incomplete ArtSync");
                                csv.WriteLine("{0:F3},{1},{2},{3},{4:F3}", now, frame.Item1, frame.Item2, frame.Item3, now - first);
                                Received++;
                                if (frame.Item1 < 0) Blackouts++;
                                wire = pos = 0;
                                continue;
                            }
                            Check(packet[9] == 0x50 && wire < 40 && n > 18, "ArtDmx opcode");
                            if (wire == 0) {
                                first = now;
                                Check(pending.TryDequeue(out frame), "unexpected ArtDmx");
                                if (frame.Item1 < 0) Array.Clear(pixels, 0, pixels.Length);
                                else XSequence.ReadAt(fseq, frame.Item1, pixels);
                                if (frame.Item2 != lastB || frame.Item3 != lastG) {
                                    lastB = frame.Item2; lastG = frame.Item3;
                                    for (int k = 0; k < 256; k++) {
                                        double level = Math.Pow(k / 255.0, lastG) * (lastB / 100.0);
                                        rgb[k] = (byte)Math.Round(level * 255);
                                        white[k] = (byte)Math.Round(level * 0.62 * 255);
                                    }
                                }
                                Check(packet[12] != 0 && (seq == 0 || packet[12] == seq % 255 + 1), "sequence discontinuity");
                                seq = packet[12];
                            }
                            int length = packet[16] * 256 + packet[17];
                            Check(seq == packet[12] && BitConverter.ToUInt16(packet, 14) == XSequence.Wires[wire]
                                && length == XSequence.Lengths[wire] && n == 18 + length, "wire sequence/length");
                            for (int j = 0; j < length; j++) {
                                byte expected = ((j & 3) == 3 ? white : rgb)[pixels[pos++]];
                                if (packet[18 + j] != expected)
                                    throw new Exception("RGBW mismatch, frame " + frame.Item1 + " channel " + pos);
                            }
                            wire++;
                        }
                        Check(wire == 0 && pending.IsEmpty, "unfinished Art-Net frame");
                    }
                } catch (Exception ex) { Failure = ex; }
            }
            public void Dispose() {
                closing = true;
                reader.Join(2000);
                fseq.Close();
                udp.Dispose();
                if (Failure != null) throw Failure;
                Check(!reader.IsAlive, "receiver failed to exit");
            }
        }

        sealed class ClockSink : IDisposable {
            readonly TcpListener listener = new TcpListener(IPAddress.Loopback, 0);
            readonly Thread receiver;
            readonly string mode;
            readonly ConcurrentQueue<int> expected = new ConcurrentQueue<int>();
            volatile Exception failure;
            internal int Frames;
            internal ClockSink(string name, LiveEngine engine) {
                mode = name;
                listener.Start();
                DownlightClock.Port = ((IPEndPoint)listener.LocalEndpoint).Port;
                engine.TestOutput += (index, b, g) => { if (index >= 0) expected.Enqueue(index); };
                receiver = new Thread(Read);
                receiver.IsBackground = true;
                receiver.Start();
            }

            void Read() {
                try {
                    using (var client = listener.AcceptTcpClient())
                    using (var stream = client.GetStream())
                    using (var csv = new StreamWriter(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, mode.Substring(2) + "-clock.csv"))) {
                        client.NoDelay = true;
                        client.ReceiveTimeout = 5000;
                        var header = new StringBuilder();
                        int ch;
                        while ((ch = stream.ReadByte()) >= 0 && ch != 10) header.Append((char)ch);
                        Check(header.ToString().StartsWith("UMXCLK01 monitor "), "bad clock header");
                        stream.WriteByte((byte)'+');
                        var reader = new BinaryReader(stream);
                        while (true) {
                            uint ms = reader.ReadUInt32();
                            uint elapsed = reader.ReadUInt32();
                            if (ms == UInt32.MaxValue) break;
                            int index;
                            Check(expected.TryDequeue(out index) && ms == index * 30, "clock differs from ArtSync frame");
                            Frames++;
                            csv.WriteLine("{0},{1}", elapsed, ms);
                            if (mode == "--linkloss" && Frames == 4) return;
                            stream.WriteByte((byte)'+');
                        }
                        Check(expected.IsEmpty, "missing final clock event");
                    }
                } catch (Exception ex) { failure = ex; }
            }

            public void Dispose() {
                listener.Stop();
                Check(receiver.Join(3000), "clock reader still running");
                if (failure != null && !(failure is SocketException && Frames == 0)) throw failure;
                Console.WriteLine("Clock matched {0} output frames.", Frames);
            }
        }

        static void Control(LiveEngine engine, string kind, double seek = 0) {
            string error = engine.SendCmd(new EngineCmd { Kind = kind, SeekSec = seek }, 9000);
            Check(string.IsNullOrEmpty(error), kind + " failed: " + error);
        }

        static void Engine(string file, int frames, string mode, int samples = 0) {
            var engine = new LiveEngine();
            var monitor = new Monitor(file, mode, engine);
            string silent = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "silence.wav");
            double seconds = mode == "--full" ? (samples > 0 ? samples / 44100.0 : frames * 0.03)
                : mode == "--end" ? 4 : 18;
            WriteSilence(silent, seconds);
            if (mode == "--rgbw") {
                engine.SetBrightness(65);
                engine.SetGamma(1.7);
            }
            engine.Start();
            using (monitor)
            using (var sync = new ClockSink(mode, engine)) {
                try {
                    var clock = Stopwatch.StartNew();
                    string error = engine.SendCmd(new EngineCmd {
                        Kind = "play", Player = "xschedule", JobId = "test", WavPath = silent,
                        Sequence = file, Frames = frames, StartSec = mode == "--offset" ? 4.59 : 0,
                        DownlightMode = "monitor", DownlightTicket = new string('b', 64), ArtnetHash = new string('a', 64),
                        Cancelled = () => mode == "--cancel" && clock.ElapsedMilliseconds > 350
                    }, 30000);
                    if (mode == "--cancel") {
                        Check(error == "Play cancelled" && !engine.Busy && monitor.Received == 0, "cancelled start emitted output");
                        Console.WriteLine("PASS cancellation before handoff");
                        return;
                    }
                    Check(string.IsNullOrEmpty(error), "start failed: " + error);
                    var status = engine.GetStatus();
                    Check((bool)status["playing"] && (bool)status["madrix_paused"], "handoff failed");
                    Console.WriteLine("Online in {0}ms, first output={1}", clock.ElapsedMilliseconds, status["sequence_frame"]);
                    Check((int)status["sequence_frame"] == (mode == "--offset" ? 153 : 0), "first cue");
                    if (mode == "--engine") {
                        Thread.Sleep(8000);
                        Check(monitor.Received > 240 && monitor.Failure == null, "output stalled");
                        Control(engine, "pause");
                        Check((bool)engine.GetStatus()["paused"], "pause");
                        Control(engine, "seek", 11.4);
                        Check((int)engine.GetStatus()["sequence_frame"] == 380, "paused frame did not refresh");
                        Thread.Sleep(100);
                        engine.SetBrightness(55);
                        engine.SetGamma(1.6);
                        Thread.Sleep(450);
                        Check((int)engine.GetStatus()["sequence_frame"] == 380, "paused frame advanced");
                        Control(engine, "pause");
                        Thread.Sleep(500);
                        Check((int)engine.GetStatus()["sequence_frame"] > 380, "resume failed");
                        Control(engine, "seek", 2.1);
                        Thread.Sleep(600);
                        int pos = (int)engine.GetStatus()["sequence_frame"];
                        Check(pos >= 70 && pos < 105, "active seek failed");
                        Control(engine, "stop");
                    } else if (mode == "--linkloss") {
                        Thread.Sleep(900);
                        status = engine.GetStatus();
                        Check((bool)status["playing"] && monitor.Received > 16 &&
                            (string)status["downlight_mode"] == "off" && (string)status["downlight_error"] != "",
                            "link loss must release downlights without stopping membrane");
                        Control(engine, "stop");
                    } else if (mode == "--offset") {
                        Check(Math.Abs((int)status["sequence_frame"] - 153) < 6, "non-zero starting position");
                        Thread.Sleep(800);
                        Control(engine, "stop");
                    } else {
                        if (mode == "--fault") engine.EndTestPlayer();
                        clock.Restart();
                        while (engine.Busy && monitor.Failure == null && clock.ElapsedMilliseconds < seconds * 1000 + 5000)
                            Thread.Sleep(50);
                    }
                    status = engine.GetStatus();
                    Console.WriteLine("Frames={0} corrected={1} repeats={2} skips={3} rejected={4} last={5} message={6}",
                        monitor.Received, status["corrected_frames"], status["repeated_frames"], status["skipped_frames"],
                        status["rejected_packets"], status["sequence_frame"], status["last_error"]);
                    Check(!engine.Busy && !(bool)status["madrix_paused"] && !(bool)status["playing"], "control not released");
                    Check((string)status["downlight_mode"] == "off", "did not release clock");
                    if (mode != "--linkloss")
                        Check((string)status["downlight_error"] == "" && sync.Frames == monitor.Received - 2, "clock lost");
                    Check(monitor.Blackouts == 2 && ((string)status["last_error"] != "") == (mode == "--fault"), "unexpected stop");
                    if (mode == "--full" || mode == "--end")
                        Check((int)status["sequence_frame"] >= Math.Min(frames, seconds * 1000 / 30) - 5, "ended too early");
                } finally { engine.Shutdown(); }
            }
            Console.WriteLine("PASS " + mode + " complete 40-universe RGBW output, ArtSync and release");
        }

        // Exercise the real agent request parser and cache under a random loopback
        // port. The offline build cannot download assets or invoke system audio.
        static Dictionary<string,object> Call(TcpListener server, LiveEngine engine, string path, object body = null) {
            var serializer = new JavaScriptSerializer();
            var request = (HttpWebRequest)WebRequest.Create("http://" + server.LocalEndpoint + path);
            request.Proxy = null;
            request.KeepAlive = false;
            request.Timeout = 35000;
            request.ServicePoint.Expect100Continue = false;
            ThreadPool.QueueUserWorkItem(_ => Program.ServeTestClient(engine, server.AcceptTcpClient()));
            if (body != null) {
                request.Method = "POST";
                request.ContentType = "application/json";
                byte[] bytes = Encoding.UTF8.GetBytes(serializer.Serialize(body));
                request.ContentLength = bytes.Length;
                using (var stream = request.GetRequestStream()) stream.Write(bytes, 0, bytes.Length);
            }
            WebResponse response;
            try { response = request.GetResponse(); }
            catch (WebException ex) { if (ex.Response == null) throw; response = ex.Response; }
            using (response)
            using (var reader = new StreamReader(response.GetResponseStream()))
                return serializer.Deserialize<Dictionary<string,object>>(reader.ReadToEnd());
        }

        static void Api(string source) {
            string id = "show_20000101_010101_abcdef";
            string dir = Path.Combine(Program.CacheRoot, id);
            Directory.CreateDirectory(dir);
            string wav = Path.Combine(dir, "clean_audio.wav");
            string art = Path.Combine(dir, "artnet_dmx_60fps.bin.gz");
            WriteSilence(wav, 18);
            File.Copy(source, art, true);
            var engine = new LiveEngine();
            engine.Start();
            var server = new TcpListener(IPAddress.Loopback, 0);
            server.Start();
            try {
                var st = Call(server, engine, "/status");
                Check((bool)st["ok"] && (bool)st["xschedule_available"] && (string)st["default_engine"] == "xschedule", "readiness");
                string prefix = "http://192.168.1.223:8095/jobs/" + id + "/";
                var play = new Dictionary<string,object> {
                    { "job_id", id }, { "play_generation", st["play_generation"] },
                    { "artnet_url", prefix + "output/artnet_dmx_60fps.bin.gz" }, { "audio_url", prefix + "clean_audio.wav" },
                    { "artnet_sha256", XSequence.Digest(art) }, { "audio_sha256", XSequence.Digest(wav) }
                };
                Check((string)st["downlight_protocol"] == "UMXCLK01", "no clock support");
                play["downlight_mode"] = "titan";
                Check(!(bool)Call(server, engine, "/play", play)["ok"] && !engine.Busy, "missing ticket");
                play.Remove("downlight_mode");
                var empty = new object();
                st = Call(server, engine, "/stop", empty);
                Check(!(bool)Call(server, engine, "/play", play)["ok"] && !engine.Busy, "stale request must be rejected");
                play["play_generation"] = st["play_generation"];
                Dictionary<string,object> pending = null;
                var first = new Thread(() => { pending = Call(server, engine, "/play", play); });
                first.Start();
                var wait = Stopwatch.StartNew();
                while (Program.PendingEngine == null && wait.ElapsedMilliseconds < 3000) Thread.Sleep(10);
                Check((bool)Call(server, engine, "/status")["preparing"], "preparing hidden");
                Check(!(bool)Call(server, engine, "/play", play)["ok"], "second request replaced preparing show");
                Call(server, engine, "/stop", empty);
                Check(first.Join(5000) && !(bool)pending["ok"] && !engine.Busy, "cancel while preparing");
                st = Call(server, engine, "/status");
                play["play_generation"] = st["play_generation"];
                st = Call(server, engine, "/play", play);
                Check((bool)st["ok"] && (bool)st["playing"] && (string)st["engine"] == "xschedule", "HTTP play");
                Check(!(bool)Call(server, engine, "/play", play)["ok"] && engine.Busy, "HTTP overlap");
                Check((bool)Call(server, engine, "/pause", empty)["paused"], "HTTP pause");
                st = Call(server, engine, "/seek", new { position_sec = 8.7 });
                Check((int)st["sequence_frame"] == 290, "HTTP seek");
                Check(!(bool)Call(server, engine, "/pause", empty)["paused"], "HTTP resume");
                Thread.Sleep(500);
                Check((int)Call(server, engine, "/status")["sequence_frame"] > 290, "HTTP timeline");
                st = Call(server, engine, "/stop", empty);
                Check(!engine.Busy && !(bool)st["playing"] && !(bool)st["madrix_paused"], "HTTP stop");
                Console.WriteLine("PASS real loopback HTTP, stale requests, concurrent stop, cache, play, pause, seek, resume and release");
            } finally { server.Stop(); engine.Shutdown(); }
        }

        public static int Main(string[] args) {
            try {
                TestFormat();
                if (args.Length == 0) return 0;
                if (args.Length == 1 && args[0] == "--rgbw") {
                    string synthetic = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "synthetic.fseq");
                    int count;
                    using (var writer = File.Create(synthetic))
                        count = XSequence.Write(new MemoryStream(Sample(240)), writer, () => false);
                    Engine(synthetic, count, "--rgbw");
                    return 0;
                }
                int frames;
                args[0] = Path.GetFullPath(args[0]);
                string file = XSequence.Prepare(args[0], XSequence.Digest(args[0]), () => false, out frames);
                Console.WriteLine("FSEQ frames={0} width={1} bytes={2} hash={3}",
                    frames, XSequence.Stride, new FileInfo(file).Length, XSequence.Digest(file));
                if (args.Length == 2 && args[1] == "--loopback") Loopback(file, frames);
                else if (args.Length == 2 && args[1] == "--api") Api(args[0]);
                else if (args.Length == 2) Engine(file, frames, args[1]);
                else if (args.Length == 3 && args[1] == "--full") Engine(file, frames, args[1], Int32.Parse(args[2]));
                return 0;
            } catch (Exception ex) {
                Console.Error.WriteLine("FAIL: " + ex.GetType().Name + " " + ex.Message + " " + ex.StackTrace);
                return 1;
            }
        }
    }
}
#endif
