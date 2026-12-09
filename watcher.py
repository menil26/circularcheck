import os
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from ingest import CIRCULARS_DIR, ingest_circulars


class CircularHandler(FileSystemEventHandler):
    def _handle_pdf(self, path: str) -> None:
        if path.lower().endswith(".pdf"):
            print(f"\nNew circular detected: {os.path.basename(path)}")
            time.sleep(1.5)
            ingest_circulars()

    def on_created(self, event) -> None:
        if not event.is_directory:
            self._handle_pdf(event.src_path)

    def on_moved(self, event) -> None:
        if not event.is_directory:
            self._handle_pdf(event.dest_path)


if __name__ == "__main__":
    os.makedirs(CIRCULARS_DIR, exist_ok=True)
    ingest_circulars()

    observer = Observer()
    observer.schedule(CircularHandler(), path=CIRCULARS_DIR, recursive=False)
    observer.start()
    print(f"Watching '{CIRCULARS_DIR}/' for new circular PDFs... (Press Ctrl+C to stop)")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()