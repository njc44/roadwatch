"""Writes reports on a separate thread so a slow model never delays video."""
import queue
import threading


class ReportWorker:
    def __init__(self, agent):
        self.agent, self.reports = agent, []
        self._q = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, incident):
        self._q.put(incident.to_dict())

    def _run(self):
        while (inc := self._q.get()) is not None:
            s = self.agent.invoke({"incident": inc})
            self.reports.append({**inc, "severity": s["severity"], "report": s["draft"],
                                 "report_source": s["source"]})

    def close(self):
        """Finish everything queued, then return the reports."""
        self._q.put(None)
        self._thread.join()
        return self.reports
