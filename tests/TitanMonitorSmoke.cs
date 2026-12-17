// Compile with tools/DownlightClock.cs only. No media, hardware drivers or
// player entry point. Replay a captured XS_OFFLINE clock exclusively in monitor mode.
using System;
using System.IO;
using System.Diagnostics;
using System.Text.RegularExpressions;
using System.Threading;

namespace UmxLiveShowAgent {
    static class XSequence { public const int StepMs = 30; }
    sealed class EngineCmd {
        public string DownlightMode = "monitor";
        public string DownlightTicket, JobId, ArtnetHash;
        public int Frames;
    }
    static class MonitorSmoke {
        public static int Main(string[] args) {
            var input = Console.ReadLine().Split(' ');
            if (input.Length != 4 || !Regex.IsMatch(input[0], @"\A[a-f0-9]{64}\z") ||
                !Regex.IsMatch(input[1], @"\Ashow_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}\z") ||
                !Regex.IsMatch(input[2], @"\A[a-f0-9]{64}\z")) return 1;
            var cmd = new EngineCmd { DownlightTicket=input[0], JobId=input[1], ArtnetHash=input[2],
                                      Frames=Int32.Parse(input[3]) };
            var lines = File.ReadAllLines(args[0]);
            int sent = 0;
            using (var relay = new DownlightClock(cmd)) {
                var time = Stopwatch.StartNew();
                foreach (string line in lines) {
                    string[] parts = line.Split(',');
                    int ms = Int32.Parse(parts[0]), pos = Int32.Parse(parts[1]);
                    if (pos < 0 || pos % 30 != 0 || pos/30 >= cmd.Frames) return 2;
                    long wait = ms - time.ElapsedMilliseconds;
                    if (wait > 0) Thread.Sleep((int)wait);
                    relay.Frame(pos / 30);
                    sent++;
                }
                Console.WriteLine("Monitor only: {0} recorded ticks over {1} ms", sent, time.ElapsedMilliseconds);
            }
            return 0;
        }
    }
}
