// Only the accepted 30 ms frame index crosses the management LAN. There are
// no DMX slots, sACN sockets, desk commands or independent timers in the player.
using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;

namespace UmxLiveShowAgent {
    internal sealed class DownlightClock : IDisposable {
        internal const string Protocol = "UMXCLK01";
#if XS_OFFLINE
        internal static int Port;
        private const string Relay = "127.0.0.1";
        internal const string Studio = "127.0.0.1";
        private const string Bind = "127.0.0.1";
#else
        private const int Port = 8097;
        private const string Relay = "192.168.1.233";
        internal const string Studio = "192.168.1.223";
        private const string Bind = "192.168.1.35";
#endif
        private readonly Socket socket = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp);
        private readonly Stopwatch elapsed = new Stopwatch();
        private readonly byte[] ack = new byte[64];
        private readonly byte[] tick = new byte[8];
        private long lastAck;
        private int outstanding;
        internal readonly string Mode;

        internal DownlightClock(EngineCmd cmd) {
            Mode = cmd.DownlightMode;
            try {
                socket.Bind(new IPEndPoint(IPAddress.Parse(Bind), 0));
                socket.NoDelay = true;
                socket.ReceiveTimeout = socket.SendTimeout = 1200;
                var connect = socket.BeginConnect(IPAddress.Parse(Relay), Port, null, null);
                using (var done = connect.AsyncWaitHandle) {
                    if (!done.WaitOne(1200)) throw new TimeoutException("Downlight relay not responding");
                    socket.EndConnect(connect);
                }
                byte[] header = Encoding.ASCII.GetBytes(Protocol + " " + Mode + " " + cmd.DownlightTicket + " " +
                    cmd.JobId + " " + cmd.ArtnetHash + " " + cmd.Frames + "\n");
                if (socket.Send(header) != header.Length || socket.Receive(ack, 1, SocketFlags.None) != 1 || ack[0] != '+')
                    throw new IOException("Downlight relay rejected this session");
                // The real-time frame path must never wait for a congested or dead peer.
                socket.Blocking = false;
            } catch {
                socket.Close();
                throw;
            }
        }

        internal void Frame(int frame) {
            if (!elapsed.IsRunning) elapsed.Start();
            long now = elapsed.ElapsedMilliseconds;
            if (socket.Poll(0, SelectMode.SelectRead)) {
                int n = socket.Receive(ack);
                if (n == 0 || n > outstanding) throw new IOException("Downlight relay disconnected");
                for (int i = 0; i < n; i++)
                    if (ack[i] != '+') throw new IOException("Invalid downlight acknowledgement");
                outstanding -= n;
                lastAck = now;
            }
            if (outstanding > 0 && (now - lastAck > 700 || outstanding >= 24))
                throw new IOException("Downlight acknowledgement timed out");
            Buffer.BlockCopy(BitConverter.GetBytes(frame * XSequence.StepMs), 0, tick, 0, 4);
            Buffer.BlockCopy(BitConverter.GetBytes((uint)now), 0, tick, 4, 4);
            if (socket.Send(tick) != tick.Length) throw new IOException("Incomplete downlight frame");
            outstanding++;
        }

        public void Dispose() {
            try {
                Array.Clear(tick, 0, tick.Length);
                for (int i = 0; i < 4; i++) tick[i] = 0xff;
                socket.Send(tick);
                socket.Shutdown(SocketShutdown.Send);
            } catch (SocketException) { }
            finally { socket.Close(); }
        }
    }
}
