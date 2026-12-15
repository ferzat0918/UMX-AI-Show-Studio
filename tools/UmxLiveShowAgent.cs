// UMX Live Show Showroom Agent v2 (Windows 64-bit native .NET Framework 4.x, zero external dependencies)
// Compile: C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /platform:x64 /target:winexe /optimize+ /r:System.Web.Extensions.dll /r:System.Windows.Forms.dll /out:C:\UmxLiveShowAgent\UmxLiveShowAgent.exe C:\UmxLiveShowAgent\UmxLiveShowAgent.cs
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;

namespace UmxLiveShowAgent {
    // --- Windows CoreAudio Master Volume COM Interop ---
    [Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IAudioEndpointVolume {
        int RegisterControlChangeNotify(IntPtr pNotify);
        int UnregisterControlChangeNotify(IntPtr pNotify);
        int GetChannelCount(out uint pnChannelCount);
        int SetMasterVolumeLevel(float fLevelDB, ref Guid pguidEventContext);
        int SetMasterVolumeLevelScalar(float fLevel, ref Guid pguidEventContext);
        int GetMasterVolumeLevel(out float pfLevelDB);
        int GetMasterVolumeLevelScalar(out float pfLevel);
        int SetChannelVolumeLevel(uint nChannel, float fLevelDB, ref Guid pguidEventContext);
        int SetChannelVolumeLevelScalar(uint nChannel, float fLevel, ref Guid pguidEventContext);
        int GetChannelVolumeLevel(uint nChannel, out float pfLevelDB);
        int GetChannelVolumeLevelScalar(uint nChannel, out float pfLevel);
        int SetMute([MarshalAs(UnmanagedType.Bool)] bool bMute, ref Guid pguidEventContext);
        int GetMute([MarshalAs(UnmanagedType.Bool)] out bool pbMute);
    }

    [Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDevice {
        int Activate(ref Guid id, int clsCtx, IntPtr activationParams, [MarshalAs(UnmanagedType.IUnknown)] out object interfacePointer);
        int OpenPropertyStore(int stgmAccess, out IntPtr ppProperties);
        int GetId([MarshalAs(UnmanagedType.LPWStr)] out string ppstrId);
    }

    [Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDeviceEnumerator {
        int EnumAudioEndpoints(int dataFlow, int dwStateMask, out IntPtr ppDevices);
        int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice ppDevice);
    }

    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
    class MMDeviceEnumeratorComObject { }

    static class CoreAudio {
        private static readonly object _lock = new object();

        public static void GetVolume(out double volumePct, out bool muted) {
            volumePct = 0.0;
            muted = false;
            lock (_lock) {
                try {
                    var enumerator = (IMMDeviceEnumerator)(new MMDeviceEnumeratorComObject());
                    IMMDevice dev;
                    enumerator.GetDefaultAudioEndpoint(0, 1, out dev);
                    Guid iid = typeof(IAudioEndpointVolume).GUID;
                    object o;
                    dev.Activate(ref iid, 23, IntPtr.Zero, out o);
                    var vol = (IAudioEndpointVolume)o;
                    float v; bool m;
                    vol.GetMasterVolumeLevelScalar(out v);
                    vol.GetMute(out m);
                    volumePct = Math.Round(v * 100.0, 1);
                    muted = m;
                } catch { }
            }
        }

        public static void SetVolume(double? volumePct, bool? muted) {
            lock (_lock) {
                try {
                    var enumerator = (IMMDeviceEnumerator)(new MMDeviceEnumeratorComObject());
                    Guid iid = typeof(IAudioEndpointVolume).GUID;
                    Guid ctx = Guid.Empty;
                    foreach (int role in new int[] { 0, 1 }) {
                        try {
                            IMMDevice dev;
                            enumerator.GetDefaultAudioEndpoint(0, role, out dev);
                            object o;
                            dev.Activate(ref iid, 23, IntPtr.Zero, out o);
                            var vol = (IAudioEndpointVolume)o;
                            if (volumePct.HasValue) {
                                float scalar = (float)Math.Max(0.0, Math.Min(1.0, volumePct.Value / 100.0));
                                vol.SetMasterVolumeLevelScalar(scalar, ref ctx);
                            }
                            if (muted.HasValue) {
                                vol.SetMute(muted.Value, ref ctx);
                            }
                        } catch { }
                    }
                } catch { }
            }
        }
    }

    // --- Dynamic Kernel WFP Filter (fwpuclnt.dll, x64) ---
    // Blocks ONLY MADRIX outbound UDP packets from 10.1.1.2:6454 at FWPM_LAYER_OUTBOUND_TRANSPORT_V4
    // even when Windows Firewall profiles are OFF and on pre-existing open UDP sockets.
    // FWPM_SESSION_FLAG_DYNAMIC guarantees the Windows kernel auto-deletes the filter if this process exits/crashes.
    static class WfpArtNetSilencer {
        private const uint RPC_C_AUTHN_WINNT = 10;
        private const uint FWPM_SESSION_FLAG_DYNAMIC = 0x00000001;
        private const uint FWP_ACTION_BLOCK = 0x00001001;
        private const uint FWP_MATCH_EQUAL = 0;
        private const uint FWP_UINT8 = 1;
        private const uint FWP_UINT16 = 2;
        private const uint FWP_UINT32 = 3;

        private static readonly Guid FWPM_LAYER_OUTBOUND_TRANSPORT_V4 = new Guid("09e61aea-d214-46e2-9b21-b26b0b2f28c8");
        private static readonly Guid FWPM_CONDITION_IP_LOCAL_ADDRESS  = new Guid("d9ee00de-c1ef-4617-bfe3-ffd8f5a08957");
        private static readonly Guid FWPM_CONDITION_IP_PROTOCOL       = new Guid("3971ef2b-623e-4f9a-8cb1-6e79b806b9a7");
        private static readonly Guid FWPM_CONDITION_IP_LOCAL_PORT     = new Guid("0c1ba1af-5765-453f-af22-a8f791ac775b");

        [StructLayout(LayoutKind.Sequential)]
        private struct FwpmDisplayData0 {
            public IntPtr name;
            public IntPtr description;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct FwpByteBlob {
            public uint size;
            public IntPtr data;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct FwpValue0 {
            public uint type;
            public ulong val;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct FwpmFilterCondition0 {
            public Guid fieldKey;
            public uint matchType;
            public FwpValue0 conditionValue;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct FwpmAction0 {
            public uint type;
            public Guid filterType;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct FwpmContextUnion {
            public ulong rawContext; // Forces 8-byte alignment + 16-byte union size on x64 (sizeof(FwpmFilter0) == 200)
            public ulong pad;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct FwpmFilter0 {
            public Guid filterKey;
            public FwpmDisplayData0 displayData;
            public uint flags;
            public IntPtr providerKey;
            public FwpByteBlob providerData;
            public Guid layerKey;
            public Guid subLayerKey;
            public FwpValue0 weight;
            public uint numFilterConditions;
            public IntPtr filterCondition;
            public FwpmAction0 action;
            public FwpmContextUnion context;
            public IntPtr reserved;
            public ulong filterId;
            public FwpValue0 effectiveWeight;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct FwpmSession0 {
            public Guid sessionKey;
            public FwpmDisplayData0 displayData;
            public uint flags;
            public uint txnWaitTimeoutInMSec;
            public uint processId;
            public IntPtr sid;
            public IntPtr username;
            public int kernelMode;
        }

        [DllImport("fwpuclnt.dll", CallingConvention = CallingConvention.Winapi, CharSet = CharSet.Unicode)]
        private static extern uint FwpmEngineOpen0(
            string serverName,
            uint authnService,
            IntPtr authIdentity,
            ref FwpmSession0 session,
            out IntPtr engineHandle);

        [DllImport("fwpuclnt.dll", CallingConvention = CallingConvention.Winapi)]
        private static extern uint FwpmEngineClose0(IntPtr engineHandle);

        [DllImport("fwpuclnt.dll", CallingConvention = CallingConvention.Winapi)]
        private static extern uint FwpmFilterAdd0(
            IntPtr engineHandle,
            ref FwpmFilter0 filter,
            IntPtr sd,
            out ulong id);

        [DllImport("fwpuclnt.dll", CallingConvention = CallingConvention.Winapi)]
        private static extern uint FwpmFilterDeleteById0(IntPtr engineHandle, ulong id);

        private static readonly object _lock = new object();
        private static IntPtr _engineHandle = IntPtr.Zero;
        private static ulong _filterId = 0;

        public static string SelfTestStructSizes() {
            int szFilter = Marshal.SizeOf(typeof(FwpmFilter0));
            int szCond = Marshal.SizeOf(typeof(FwpmFilterCondition0));
            if (szFilter != 200 || szCond != 40) {
                return "WFP struct layout mismatch: FwpmFilter0=" + szFilter + " (expected 200), FwpmFilterCondition0=" + szCond + " (expected 40)";
            }
            return "";
        }

        public static string SetBlocked(bool block) {
            lock (_lock) {
                if (!block) {
                    if (_engineHandle != IntPtr.Zero) {
                        if (_filterId != 0) {
                            try { FwpmFilterDeleteById0(_engineHandle, _filterId); } catch { }
                            _filterId = 0;
                        }
                        try { FwpmEngineClose0(_engineHandle); } catch { }
                        _engineHandle = IntPtr.Zero;
                    }
                    return "";
                }

                if (_engineHandle != IntPtr.Zero && _filterId != 0) {
                    return ""; // Already active
                }

                string szErr = SelfTestStructSizes();
                if (!string.IsNullOrEmpty(szErr)) return szErr;

                IntPtr sessNamePtr = IntPtr.Zero;
                IntPtr filtNamePtr = IntPtr.Zero;
                IntPtr condMem = IntPtr.Zero;
                try {
                    sessNamePtr = Marshal.StringToHGlobalUni("UMX Live Show Dynamic WFP Session");
                    var session = new FwpmSession0 {
                        flags = FWPM_SESSION_FLAG_DYNAMIC,
                        displayData = new FwpmDisplayData0 { name = sessNamePtr, description = IntPtr.Zero },
                    };

                    uint rc = FwpmEngineOpen0(null, RPC_C_AUTHN_WINNT, IntPtr.Zero, ref session, out _engineHandle);
                    if (rc != 0) {
                        _engineHandle = IntPtr.Zero;
                        return "FwpmEngineOpen0 failed: 0x" + rc.ToString("X8");
                    }

                    // Match ONLY outbound UDP from 10.1.1.2:6454 (MADRIX2.exe OpDmx & OpSync)
                    var conds = new FwpmFilterCondition0[3];
                    conds[0] = new FwpmFilterCondition0 {
                        fieldKey = FWPM_CONDITION_IP_LOCAL_ADDRESS,
                        matchType = FWP_MATCH_EQUAL,
                        conditionValue = new FwpValue0 { type = FWP_UINT32, val = 0x0A010102UL }, // 10.1.1.2 host byte order
                    };
                    conds[1] = new FwpmFilterCondition0 {
                        fieldKey = FWPM_CONDITION_IP_PROTOCOL,
                        matchType = FWP_MATCH_EQUAL,
                        conditionValue = new FwpValue0 { type = FWP_UINT8, val = 17UL }, // IPPROTO_UDP
                    };
                    conds[2] = new FwpmFilterCondition0 {
                        fieldKey = FWPM_CONDITION_IP_LOCAL_PORT,
                        matchType = FWP_MATCH_EQUAL,
                        conditionValue = new FwpValue0 { type = FWP_UINT16, val = 6454UL }, // MADRIX source port
                    };

                    int condSize = Marshal.SizeOf(typeof(FwpmFilterCondition0));
                    condMem = Marshal.AllocHGlobal(condSize * conds.Length);
                    for (int i = 0; i < conds.Length; i++) {
                        Marshal.StructureToPtr(conds[i], new IntPtr(condMem.ToInt64() + i * condSize), false);
                    }

                    filtNamePtr = Marshal.StringToHGlobalUni("UMX AI Show Pause MADRIX Art-Net");
                    var filter = new FwpmFilter0 {
                        displayData = new FwpmDisplayData0 { name = filtNamePtr, description = IntPtr.Zero },
                        layerKey = FWPM_LAYER_OUTBOUND_TRANSPORT_V4,
                        subLayerKey = Guid.Empty, // FWPM_SUBLAYER_UNIVERSAL
                        weight = new FwpValue0 { type = FWP_UINT8, val = 15UL },
                        numFilterConditions = (uint)conds.Length,
                        filterCondition = condMem,
                        action = new FwpmAction0 { type = FWP_ACTION_BLOCK, filterType = Guid.Empty },
                    };

                    ulong fid;
                    rc = FwpmFilterAdd0(_engineHandle, ref filter, IntPtr.Zero, out fid);
                    if (rc != 0) {
                        FwpmEngineClose0(_engineHandle);
                        _engineHandle = IntPtr.Zero;
                        return "FwpmFilterAdd0 failed: 0x" + rc.ToString("X8");
                    }
                    _filterId = fid;
                    return "";
                } finally {
                    if (condMem != IntPtr.Zero) Marshal.FreeHGlobal(condMem);
                    if (filtNamePtr != IntPtr.Zero) Marshal.FreeHGlobal(filtNamePtr);
                    if (sessNamePtr != IntPtr.Zero) Marshal.FreeHGlobal(sessNamePtr);
                }
            }
        }
    }

    // --- Single-Threaded Win32 MCI Audio + H807SA-Matched 33.33fps (30ms) ArtSync RGBW Engine ---
    class EngineCmd {
        public string Kind;
        public string JobId;
        public string WavPath;
        public string ArtnetGzPath;
        public double StartSec;
        public double SeekSec;
        public ManualResetEventSlim Done = new ManualResetEventSlim(false);
        public string Error;
    }

    class LiveEngine {
        [DllImport("winmm.dll", CharSet = CharSet.Unicode)]
        private static extern int mciSendStringW(string lpstrCommand, StringBuilder lpstrReturnString, int uReturnLength, IntPtr hwndCallback);

        private const string ARTNET_BIND_IP = "10.1.1.2";
        private const int ARTNET_LOCAL_PORT = 56454;
        private const string ARTNET_TARGET_IP = "10.1.1.10";
        private const string ARTNET_SYNC_IP = "10.255.255.255";
        private const int ARTNET_PORT = 6454;

        private const double FRAME_PERIOD_MS = 30.0; // Matches H807SA <frametime value="30"/> (33.33 fps)
        private const int DARK_CUTOFF = 0;           // Preserve dim cues before gamma, brightness and white balance.
        private const double WHITE_BALANCE = 0.62;   // Optical balance for high-efficacy W LED die

        // Exact MADRIX <fullframes value="0"/> patched DMX lengths per wire universe (from 展厅.msz)
        private static readonly Dictionary<ushort, int> MadrixUniDmxLens = new Dictionary<ushort, int> {
            { 3, 468 },  { 6, 452 },  { 9, 452 },  { 13, 388 }, { 16, 388 }, { 20, 320 },
            { 27, 456 }, { 30, 456 }, { 33, 456 }, { 50, 292 }, { 53, 292 }, { 56, 292 },
            { 59, 292 }, { 62, 292 }, { 65, 292 }, { 68, 236 }, { 71, 236 },
        };

        private readonly ConcurrentQueue<EngineCmd> _queue = new ConcurrentQueue<EngineCmd>();
        private readonly AutoResetEvent _wake = new AutoResetEvent(false);
        private Thread _thread;

        private volatile bool _playing = false;
        private volatile bool _paused = false;
        private volatile bool _madrixPaused = false;
        private volatile string _jobId = "";
        private volatile string _lastError = "";
        private double _durationSec = 0.0;
        private double _positionSec = 0.0;
        private double _brightnessPct = 60.0;
        private double _gamma = 2.2;
        private double _measuredFps = 0.0;

        // Precomputed 256-entry perceptual-to-linear PWM LUTs (swapped atomically on setting change)
        private volatile byte[] _lutRgb = new byte[256];
        private volatile byte[] _lutW = new byte[256];

        // Loaded Art-Net binary show data
        private int _fps = 60;
        private int _numUnis = 0;
        private int _numFrames = 0;
        private ushort[] _wireUnis = new ushort[0];
        private int[] _uniDmxLens = new int[0];
        private byte[] _dmxFrames = null;
        private byte _seq = 1;

        private UdpClient _udp = null;
        private readonly IPEndPoint _targetEp = new IPEndPoint(IPAddress.Parse(ARTNET_TARGET_IP), ARTNET_PORT);
        private readonly IPEndPoint _syncEp = new IPEndPoint(IPAddress.Parse(ARTNET_SYNC_IP), ARTNET_PORT);
        private readonly byte[] _pkt = new byte[530];
        private readonly byte[] _syncPkt = new byte[] {
            0x41, 0x72, 0x74, 0x2D, 0x4E, 0x65, 0x74, 0x00, // "Art-Net\0"
            0x00, 0x52,                                     // OpSync (0x5200 LE)
            0x00, 0x0E,                                     // ProtVer 14 (BE)
            0x00, 0x00                                      // Aux1, Aux2
        };

        private readonly Stopwatch _clock = new Stopwatch();
        private double _clockBaseSec = 0.0;
        private long _lastMciPollMs = 0;
        private long _nextSendTick = 0;
        private long _lastPauseRefreshMs = 0;
        private long _fpsWindowStartMs = 0;
        private int _fpsFramesInWindow = 0;
        private bool _mciOpen = false;

        private static readonly long FramePeriodTicks = (long)Math.Round(Stopwatch.Frequency * (FRAME_PERIOD_MS / 1000.0));
        private static readonly long InterPacketTicks = Math.Max(1, Stopwatch.Frequency / 10000); // ~100 us pacing

        public LiveEngine() {
            byte[] header = Encoding.ASCII.GetBytes("Art-Net\0");
            Buffer.BlockCopy(header, 0, _pkt, 0, 8);
            _pkt[8] = 0x00; _pkt[9] = 0x50;   // OpDmx (0x5000 LE)
            _pkt[10] = 0x00; _pkt[11] = 0x0E; // ProtVer 14 (BE)
            _pkt[13] = 0x00;                  // Physical
            RebuildLuts();
        }

        private void RebuildLuts() {
            double scale = Math.Max(0.0, Math.Min(1.0, _brightnessPct / 100.0));
            double gamma = Math.Max(1.0, Math.Min(3.0, _gamma));
            byte[] rgb = new byte[256];
            byte[] w = new byte[256];
            for (int v = 0; v < 256; v++) {
                if (v <= DARK_CUTOFF) {
                    rgb[v] = 0;
                    w[v] = 0;
                } else {
                    double norm = (v - DARK_CUTOFF) / (255.0 - DARK_CUTOFF);
                    double lin = Math.Pow(norm, gamma) * scale;
                    int rVal = (int)Math.Round(lin * 255.0);
                    int wVal = (int)Math.Round(lin * WHITE_BALANCE * 255.0);
                    rgb[v] = (byte)(rVal < 0 ? 0 : (rVal > 255 ? 255 : rVal));
                    w[v] = (byte)(wVal < 0 ? 0 : (wVal > 255 ? 255 : wVal));
                }
            }
            _lutRgb = rgb;
            _lutW = w;
        }

        public void Start() {
            string szErr = WfpArtNetSilencer.SelfTestStructSizes();
            if (!string.IsNullOrEmpty(szErr)) _lastError = szErr;
            SetMadrixArtNetPaused(false);
            _thread = new Thread(RunLoop);
            _thread.IsBackground = true;
            _thread.Priority = ThreadPriority.AboveNormal;
            _thread.SetApartmentState(ApartmentState.STA);
            _thread.Start();
        }

        public void Shutdown() {
            try {
                SendCmd(new EngineCmd { Kind = "stop" }, 2000);
            } catch { }
            SetMadrixArtNetPaused(false);
        }

        public void SetBrightness(double pct) {
            _brightnessPct = Math.Max(0.0, Math.Min(100.0, pct));
            RebuildLuts();
            _lastPauseRefreshMs = 0;
        }

        public void SetGamma(double gamma) {
            _gamma = Math.Max(1.0, Math.Min(3.0, gamma));
            RebuildLuts();
            _lastPauseRefreshMs = 0;
        }

        public string SendCmd(EngineCmd cmd, int timeoutMs = 15000) {
            _queue.Enqueue(cmd);
            _wake.Set();
            if (!cmd.Done.Wait(timeoutMs)) return "Engine command timed out";
            return cmd.Error;
        }

        public Dictionary<string, object> GetStatus() {
            double vol; bool muted;
            CoreAudio.GetVolume(out vol, out muted);
            return new Dictionary<string, object> {
                { "ok", true },
                { "playing", _playing },
                { "paused", _paused },
                { "job_id", _jobId },
                { "position_sec", Math.Round(_positionSec, 2) },
                { "duration_sec", Math.Round(_durationSec, 2) },
                { "volume_pct", vol },
                { "muted", muted },
                { "brightness_pct", Math.Round(_brightnessPct, 1) },
                { "gamma", Math.Round(_gamma, 2) },
                { "madrix_paused", _madrixPaused },
                { "artnet_fps", Math.Round(_measuredFps, 1) },
                { "universes", _numUnis },
                { "last_error", _lastError },
            };
        }

        private void EnsureUdp() {
            if (_udp != null) return;
            try {
                _udp = new UdpClient(new IPEndPoint(IPAddress.Parse(ARTNET_BIND_IP), ARTNET_LOCAL_PORT));
            } catch {
                try {
                    _udp = new UdpClient(new IPEndPoint(IPAddress.Parse(ARTNET_BIND_IP), 0));
                } catch {
                    _udp = new UdpClient(0);
                }
            }
            _udp.EnableBroadcast = true;
            _udp.Client.SendBufferSize = 1024 * 1024;
        }

        private void SetMadrixArtNetPaused(bool pause) {
            string err = WfpArtNetSilencer.SetBlocked(pause);
            if (!string.IsNullOrEmpty(err)) {
                _lastError = err;
                if (pause) throw new Exception(err);
            } else {
                _madrixPaused = pause;
            }
        }

        private string Mci(string cmd) {
            var sb = new StringBuilder(256);
            int rc = mciSendStringW(cmd, sb, sb.Capacity, IntPtr.Zero);
            if (rc != 0) throw new Exception("MCI error " + rc + " on: " + cmd);
            return sb.ToString().Trim();
        }

        private void CloseMci() {
            if (_mciOpen) {
                try { mciSendStringW("stop umxshow", null, 0, IntPtr.Zero); } catch { }
                try { mciSendStringW("close umxshow", null, 0, IntPtr.Zero); } catch { }
                _mciOpen = false;
            }
        }

        private void LoadArtnetBin(string gzPath) {
            using (var fs = File.OpenRead(gzPath))
            using (var gz = new GZipStream(fs, CompressionMode.Decompress))
            using (var ms = new MemoryStream()) {
                gz.CopyTo(ms);
                byte[] all = ms.ToArray();
                if (all.Length < 20 || Encoding.ASCII.GetString(all, 0, 8) != "UMXART01") {
                    throw new Exception("Invalid UMXART01 Art-Net stream header");
                }
                int fps = BitConverter.ToInt32(all, 8);
                int nUnis = BitConverter.ToInt32(all, 12);
                int nFrames = BitConverter.ToInt32(all, 16);
                int headerEnd = 20 + nUnis * 2;
                int expectedBytes = nFrames * nUnis * 512;
                if (all.Length < headerEnd + expectedBytes) {
                    throw new Exception("Truncated Art-Net payload");
                }
                ushort[] unis = new ushort[nUnis];
                int[] lens = new int[nUnis];
                for (int i = 0; i < nUnis; i++) {
                    unis[i] = BitConverter.ToUInt16(all, 20 + i * 2);
                    int exactLen;
                    lens[i] = MadrixUniDmxLens.TryGetValue(unis[i], out exactLen) ? exactLen : 512;
                }
                byte[] frames = new byte[expectedBytes];
                Buffer.BlockCopy(all, headerEnd, frames, 0, expectedBytes);

                _fps = Math.Max(1, fps);
                _numUnis = nUnis;
                _numFrames = nFrames;
                _wireUnis = unis;
                _uniDmxLens = lens;
                _dmxFrames = frames;
                _durationSec = (double)_numFrames / (double)_fps;
            }
        }

        private static void SpinWaitTicks(long targetTick) {
            while (Stopwatch.GetTimestamp() < targetTick) {
                Thread.SpinWait(20);
            }
        }

        private void SendArtnetFrame(double fExact, bool blackout) {
            if (_numUnis <= 0 || _wireUnis == null) return;
            EnsureUdp();

            int stride = _numUnis * 512;
            int f0 = 0, f1 = 0;
            double frac = 0.0;
            if (!blackout && _numFrames > 0) {
                if (fExact < 0.0) fExact = 0.0;
                if (fExact > _numFrames - 1) fExact = _numFrames - 1;
                f0 = (int)Math.Floor(fExact);
                f1 = f0 + 1 < _numFrames ? f0 + 1 : f0;
                frac = fExact - f0;
            }
            int baseOff0 = f0 * stride;
            int baseOff1 = f1 * stride;
            bool doInterp = !blackout && f1 != f0 && frac > 0.001 && frac < 0.999;

            byte[] lutRgb = _lutRgb;
            byte[] lutW = _lutW;

            _seq++;
            if (_seq == 0) _seq = 1;
            _pkt[12] = _seq;

            long nextPktTick = Stopwatch.GetTimestamp();
            for (int u = 0; u < _numUnis; u++) {
                ushort wu = _wireUnis[u];
                int dmxLen = _uniDmxLens[u];
                _pkt[14] = (byte)(wu & 0xFF);
                _pkt[15] = (byte)((wu >> 8) & 0x7F);
                _pkt[16] = (byte)((dmxLen >> 8) & 0xFF);
                _pkt[17] = (byte)(dmxLen & 0xFF);

                int srcOff0 = baseOff0 + u * 512;
                int srcOff1 = baseOff1 + u * 512;
                if (blackout || _dmxFrames == null || srcOff0 + dmxLen > _dmxFrames.Length) {
                    Array.Clear(_pkt, 18, dmxLen);
                } else if (!doInterp) {
                    for (int ch = 0; ch < dmxLen; ch++) {
                        int raw = _dmxFrames[srcOff0 + ch];
                        _pkt[18 + ch] = ((ch & 3) == 3) ? lutW[raw] : lutRgb[raw];
                    }
                } else {
                    for (int ch = 0; ch < dmxLen; ch++) {
                        int v0 = _dmxFrames[srcOff0 + ch];
                        int v1 = _dmxFrames[srcOff1 + ch];
                        int raw = v0 + (int)Math.Round((v1 - v0) * frac);
                        if (raw < 0) raw = 0;
                        else if (raw > 255) raw = 255;
                        _pkt[18 + ch] = ((ch & 3) == 3) ? lutW[raw] : lutRgb[raw];
                    }
                }

                if (u > 0) {
                    SpinWaitTicks(nextPktTick);
                }
                _udp.Send(_pkt, 18 + dmxLen, _targetEp);
                nextPktTick = Stopwatch.GetTimestamp() + InterPacketTicks;
            }

            // Broadcast ArtSync (0x5200) so all 40 H807SA ports latch simultaneously
            SpinWaitTicks(nextPktTick);
            try {
                _udp.Send(_syncPkt, _syncPkt.Length, _syncEp);
            } catch { }
        }

        private void StopInternal() {
            CloseMci();
            _playing = false;
            _paused = false;
            _clock.Reset();
            _measuredFps = 0.0;
            if (_numUnis > 0 && _madrixPaused) {
                for (int i = 0; i < 2; i++) {
                    try { SendArtnetFrame(0.0, true); } catch { }
                    Thread.Sleep(30);
                }
            }
            SetMadrixArtNetPaused(false);
        }

        private void RunLoop() {
            while (true) {
                EngineCmd cmd;
                while (_queue.TryDequeue(out cmd)) {
                    try {
                        if (cmd.Kind == "play") {
                            StopInternal();
                            LoadArtnetBin(cmd.ArtnetGzPath);
                            _jobId = cmd.JobId;
                            _lastError = "";
                            SetMadrixArtNetPaused(true);
                            Thread.Sleep(35); // Let any in-flight MADRIX frame finish before we take over
                            Mci("open \"" + cmd.WavPath + "\" type waveaudio alias umxshow");
                            _mciOpen = true;
                            Mci("set umxshow time format milliseconds");
                            int startMs = Math.Max(0, (int)Math.Round(cmd.StartSec * 1000.0));
                            Mci("play umxshow from " + startMs);
                            _clockBaseSec = startMs / 1000.0;
                            _positionSec = _clockBaseSec;
                            _clock.Restart();
                            _lastMciPollMs = 0;
                            _nextSendTick = Stopwatch.GetTimestamp();
                            _fpsWindowStartMs = _clock.ElapsedMilliseconds;
                            _fpsFramesInWindow = 0;
                            _playing = true;
                            _paused = false;
                        } else if (cmd.Kind == "pause") {
                            if (_playing && _mciOpen) {
                                if (!_paused) {
                                    Mci("pause umxshow");
                                    _positionSec = _clockBaseSec + _clock.Elapsed.TotalSeconds;
                                    _clock.Stop();
                                    _paused = true;
                                    _lastPauseRefreshMs = 0;
                                } else {
                                    Mci("resume umxshow");
                                    _clockBaseSec = _positionSec;
                                    _clock.Restart();
                                    _nextSendTick = Stopwatch.GetTimestamp();
                                    _paused = false;
                                }
                            }
                        } else if (cmd.Kind == "seek") {
                            if (_playing && _mciOpen) {
                                double target = Math.Max(0.0, Math.Min(_durationSec - 0.05, cmd.SeekSec));
                                int ms = (int)Math.Round(target * 1000.0);
                                Mci("play umxshow from " + ms);
                                if (_paused) Mci("pause umxshow");
                                _clockBaseSec = target;
                                _positionSec = target;
                                if (_paused) {
                                    _clock.Reset();
                                    _lastPauseRefreshMs = 0;
                                } else {
                                    _clock.Restart();
                                    _nextSendTick = Stopwatch.GetTimestamp();
                                }
                            }
                        } else if (cmd.Kind == "stop") {
                            StopInternal();
                        }
                    } catch (Exception ex) {
                        cmd.Error = ex.Message;
                        _lastError = ex.Message;
                        try { StopInternal(); } catch { }
                    } finally {
                        cmd.Done.Set();
                    }
                }

                if (_playing && !_paused) {
                    long nowMs = _clock.ElapsedMilliseconds;
                    double estSec = _clockBaseSec + _clock.Elapsed.TotalSeconds;

                    // Re-anchor softly against Win32 MCI hardware audio clock every 500ms
                    if (nowMs - _lastMciPollMs >= 500 && _mciOpen) {
                        _lastMciPollMs = nowMs;
                        try {
                            string mode = Mci("status umxshow mode");
                            if (mode == "stopped") {
                                StopInternal();
                                continue;
                            }
                            string posStr = Mci("status umxshow position");
                            long mciMs;
                            if (long.TryParse(posStr, out mciMs)) {
                                double mciSec = mciMs / 1000.0;
                                if (Math.Abs(mciSec - estSec) > 0.035) {
                                    _clockBaseSec = mciSec;
                                    _clock.Restart();
                                    estSec = mciSec;
                                    nowMs = 0;
                                    _lastMciPollMs = 0;
                                    _fpsWindowStartMs = 0;
                                    _fpsFramesInWindow = 0;
                                }
                            }
                        } catch { }
                    }

                    _positionSec = estSec;
                    if (estSec >= _durationSec + 0.15) {
                        StopInternal();
                        continue;
                    }

                    long nowTick = Stopwatch.GetTimestamp();
                    long remTicks = _nextSendTick - nowTick;
                    if (remTicks <= 0) {
                        try {
                            SendArtnetFrame(estSec * _fps, false);
                            _fpsFramesInWindow++;
                            if (nowMs - _fpsWindowStartMs >= 1000) {
                                _measuredFps = _fpsFramesInWindow * 1000.0 / Math.Max(1, nowMs - _fpsWindowStartMs);
                                _fpsWindowStartMs = nowMs;
                                _fpsFramesInWindow = 0;
                            }
                        } catch (Exception ex) {
                            _lastError = "ArtNet send err: " + ex.Message;
                        }
                        _nextSendTick += FramePeriodTicks;
                        long afterTick = Stopwatch.GetTimestamp();
                        if (_nextSendTick < afterTick - FramePeriodTicks) {
                            _nextSendTick = afterTick + FramePeriodTicks;
                        }
                    } else {
                        double remMs = remTicks * 1000.0 / Stopwatch.Frequency;
                        if (remMs > 5.0) {
                            Thread.Sleep(Math.Min(4, (int)(remMs - 3.0)));
                        } else if (remMs > 1.5) {
                            Thread.Sleep(1);
                        } else {
                            SpinWaitTicks(_nextSendTick);
                        }
                    }
                } else if (_playing && _paused) {
                    // Refresh paused frame at ~4 Hz with ArtSync so H807SA holds look cleanly
                    long nowMs = Environment.TickCount & Int32.MaxValue;
                    if (_lastPauseRefreshMs == 0 || Math.Abs(nowMs - _lastPauseRefreshMs) >= 250) {
                        try { SendArtnetFrame(_positionSec * _fps, false); } catch { }
                        _lastPauseRefreshMs = nowMs;
                    }
                    _wake.WaitOne(50);
                } else {
                    _wake.WaitOne(100);
                }
            }
        }
    }

    class Program {
        private static readonly string CacheRoot = @"C:\UmxLiveShowAgent\cache";
        private static readonly JavaScriptSerializer Json = new JavaScriptSerializer();
        private static LiveEngine _engine;

        static void Main(string[] args) {
            Directory.CreateDirectory(CacheRoot);
            _engine = new LiveEngine();
            _engine.Start();
            AppDomain.CurrentDomain.ProcessExit += (s, e) => { _engine.Shutdown(); };

            var listener = new TcpListener(IPAddress.Any, 8096);
            listener.Start();

            while (true) {
                try {
                    var client = listener.AcceptTcpClient();
                    ThreadPool.QueueUserWorkItem(_ => HandleClient(client));
                } catch { Thread.Sleep(50); }
            }
        }

        private static void DownloadIfNeeded(string url, string dstPath) {
            if (File.Exists(dstPath) && new FileInfo(dstPath).Length > 1024) return;
            Directory.CreateDirectory(Path.GetDirectoryName(dstPath));
            string tmp = dstPath + ".tmp";
            using (var wc = new WebClient()) {
                wc.DownloadFile(url, tmp);
            }
            if (File.Exists(dstPath)) File.Delete(dstPath);
            File.Move(tmp, dstPath);
        }

        private static double? TryGetDouble(Dictionary<string, object> d, string k) {
            if (d == null || !d.ContainsKey(k) || d[k] == null) return null;
            double v;
            return double.TryParse(Convert.ToString(d[k]), out v) ? (double?)v : null;
        }

        private static bool? TryGetBool(Dictionary<string, object> d, string k) {
            if (d == null || !d.ContainsKey(k) || d[k] == null) return null;
            bool v;
            return bool.TryParse(Convert.ToString(d[k]), out v) ? (bool?)v : null;
        }

        private static string TryGetString(Dictionary<string, object> d, string k) {
            if (d == null || !d.ContainsKey(k) || d[k] == null) return "";
            return Convert.ToString(d[k]) ?? "";
        }

        private static void SendJson(NetworkStream ns, int statusCode, object obj) {
            string body = Json.Serialize(obj);
            byte[] bodyBytes = Encoding.UTF8.GetBytes(body);
            string statusText = statusCode == 200 ? "OK" : (statusCode == 400 ? "Bad Request" : "Internal Server Error");
            string hdr = "HTTP/1.1 " + statusCode + " " + statusText + "\r\n" +
                         "Content-Type: application/json; charset=utf-8\r\n" +
                         "Access-Control-Allow-Origin: *\r\n" +
                         "Content-Length: " + bodyBytes.Length + "\r\n" +
                         "Connection: close\r\n\r\n";
            byte[] hdrBytes = Encoding.ASCII.GetBytes(hdr);
            ns.Write(hdrBytes, 0, hdrBytes.Length);
            ns.Write(bodyBytes, 0, bodyBytes.Length);
            ns.Flush();
        }

        private static void HandleClient(TcpClient client) {
            using (client) {
                try {
                    client.ReceiveTimeout = 10000;
                    client.SendTimeout = 10000;
                    var ns = client.GetStream();
                    var ms = new MemoryStream();
                    byte[] buf = new byte[4096];
                    int headerEnd = -1;
                    int contentLen = 0;

                    while (headerEnd < 0) {
                        int n = ns.Read(buf, 0, buf.Length);
                        if (n <= 0) return;
                        ms.Write(buf, 0, n);
                        string s = Encoding.ASCII.GetString(ms.ToArray());
                        headerEnd = s.IndexOf("\r\n\r\n");
                        if (ms.Length > 65536) return;
                    }

                    byte[] raw = ms.ToArray();
                    string headerStr = Encoding.ASCII.GetString(raw, 0, headerEnd);
                    string[] lines = headerStr.Split(new string[] { "\r\n" }, StringSplitOptions.None);
                    if (lines.Length == 0) return;
                    string[] reqParts = lines[0].Split(' ');
                    string method = reqParts.Length > 0 ? reqParts[0].ToUpperInvariant() : "GET";
                    string path = reqParts.Length > 1 ? reqParts[1].Split('?')[0] : "/";

                    foreach (string line in lines) {
                        if (line.StartsWith("Content-Length:", StringComparison.OrdinalIgnoreCase)) {
                            int.TryParse(line.Substring(15).Trim(), out contentLen);
                        }
                    }

                    int bodyStart = headerEnd + 4;
                    int already = raw.Length - bodyStart;
                    byte[] bodyBytes = new byte[Math.Max(0, contentLen)];
                    if (already > 0 && contentLen > 0) {
                        Buffer.BlockCopy(raw, bodyStart, bodyBytes, 0, Math.Min(already, contentLen));
                    }
                    int readTotal = Math.Min(already, contentLen);
                    while (readTotal < contentLen) {
                        int n = ns.Read(bodyBytes, readTotal, contentLen - readTotal);
                        if (n <= 0) break;
                        readTotal += n;
                    }

                    Dictionary<string, object> body = null;
                    if (contentLen > 0) {
                        string bodyStr = Encoding.UTF8.GetString(bodyBytes, 0, readTotal);
                        try { body = Json.Deserialize<Dictionary<string, object>>(bodyStr); } catch { }
                    }

                    if (method == "OPTIONS") {
                        string opts = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET,POST,OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n";
                        byte[] ob = Encoding.ASCII.GetBytes(opts);
                        ns.Write(ob, 0, ob.Length);
                        return;
                    }

                    if (path == "/status" || path == "/health") {
                        SendJson(ns, 200, _engine.GetStatus());
                        return;
                    }
                    if (method == "POST" && path == "/volume") {
                        CoreAudio.SetVolume(TryGetDouble(body, "volume_pct"), TryGetBool(body, "muted"));
                        SendJson(ns, 200, _engine.GetStatus());
                        return;
                    }
                    if (method == "POST" && path == "/brightness") {
                        double? b = TryGetDouble(body, "brightness_pct");
                        if (b.HasValue) _engine.SetBrightness(b.Value);
                        double? g = TryGetDouble(body, "gamma");
                        if (g.HasValue) _engine.SetGamma(g.Value);
                        SendJson(ns, 200, _engine.GetStatus());
                        return;
                    }
                    if (method == "POST" && path == "/gamma") {
                        double? g = TryGetDouble(body, "gamma");
                        if (g.HasValue) _engine.SetGamma(g.Value);
                        SendJson(ns, 200, _engine.GetStatus());
                        return;
                    }
                    if (method == "POST" && path == "/play") {
                        string jobId = TryGetString(body, "job_id");
                        string artUrl = TryGetString(body, "artnet_url");
                        string audUrl = TryGetString(body, "audio_url");
                        if (string.IsNullOrEmpty(jobId) || string.IsNullOrEmpty(artUrl) || string.IsNullOrEmpty(audUrl)) {
                            SendJson(ns, 400, new Dictionary<string, object> { { "ok", false }, { "error", "job_id, artnet_url, audio_url required" } });
                            return;
                        }
                        double? vol = TryGetDouble(body, "volume_pct");
                        bool? mut = TryGetBool(body, "muted");
                        if (vol.HasValue || mut.HasValue) CoreAudio.SetVolume(vol, mut);
                        double? br = TryGetDouble(body, "brightness_pct");
                        if (br.HasValue) _engine.SetBrightness(br.Value);
                        double? gm = TryGetDouble(body, "gamma");
                        if (gm.HasValue) _engine.SetGamma(gm.Value);
                        double startSec = TryGetDouble(body, "start_sec") ?? 0.0;

                        string jDir = Path.Combine(CacheRoot, jobId);
                        string artPath = Path.Combine(jDir, "artnet_dmx_60fps.bin.gz");
                        string wavPath = Path.Combine(jDir, "clean_audio.wav");
                        DownloadIfNeeded(artUrl, artPath);
                        DownloadIfNeeded(audUrl, wavPath);

                        string err = _engine.SendCmd(new EngineCmd {
                            Kind = "play", JobId = jobId, ArtnetGzPath = artPath, WavPath = wavPath, StartSec = startSec
                        }, 20000);
                        if (!string.IsNullOrEmpty(err)) {
                            SendJson(ns, 500, new Dictionary<string, object> { { "ok", false }, { "error", err } });
                            return;
                        }
                        SendJson(ns, 200, _engine.GetStatus());
                        return;
                    }
                    if (method == "POST" && path == "/pause") {
                        string err = _engine.SendCmd(new EngineCmd { Kind = "pause" }, 5000);
                        if (!string.IsNullOrEmpty(err)) {
                            SendJson(ns, 500, new Dictionary<string, object> { { "ok", false }, { "error", err } });
                            return;
                        }
                        SendJson(ns, 200, _engine.GetStatus());
                        return;
                    }
                    if (method == "POST" && path == "/seek") {
                        double pos = TryGetDouble(body, "position_sec") ?? 0.0;
                        string err = _engine.SendCmd(new EngineCmd { Kind = "seek", SeekSec = pos }, 5000);
                        if (!string.IsNullOrEmpty(err)) {
                            SendJson(ns, 500, new Dictionary<string, object> { { "ok", false }, { "error", err } });
                            return;
                        }
                        SendJson(ns, 200, _engine.GetStatus());
                        return;
                    }
                    if (method == "POST" && path == "/stop") {
                        _engine.SendCmd(new EngineCmd { Kind = "stop" }, 5000);
                        SendJson(ns, 200, _engine.GetStatus());
                        return;
                    }

                    SendJson(ns, 400, new Dictionary<string, object> { { "ok", false }, { "error", "Unknown route: " + path } });
                } catch (Exception ex) {
                    try { SendJson(client.GetStream(), 500, new Dictionary<string, object> { { "ok", false }, { "error", ex.Message } }); } catch { }
                }
            }
        }
    }
}
