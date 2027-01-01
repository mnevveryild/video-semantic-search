import type { ChangeEvent } from "react";
import type { Job, VideoSummary } from "./api";
import { clock, videoName } from "./format";

const JOB_TEXT: Record<Job["status"], string> = {
  queued: "Sırada bekliyor",
  transcribing: "Konuşma yazıya dökülüyor",
  describing: "Özet ve bölümler yazılıyor",
  done: "Hazır",
  failed: "İşlenemedi",
};

type Props = {
  videos: VideoSummary[];
  jobs: Job[];
  selectedId: string | null;
  uploading: boolean;
  onSelect: (id: string) => void;
  onUpload: (file: File) => void;
};

export function Library({ videos, jobs, selectedId, uploading, onSelect, onUpload }: Props) {
  function pickFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file) onUpload(file);
    // Aynı dosya tekrar seçilebilsin.
    event.target.value = "";
  }

  return (
    <section className="library" aria-labelledby="library-title">
      <div className="library-head">
        <h2 id="library-title">Videolar</h2>
        <label className={uploading ? "upload upload-busy" : "upload"}>
          {uploading ? "Yükleniyor…" : "Video yükle"}
          <input
            type="file"
            accept=".mp4,.mkv,.mov,.webm,.mp3,.wav,.m4a"
            disabled={uploading}
            onChange={pickFile}
          />
        </label>
      </div>
      <ul className="library-list">
        {jobs
          .filter((job) => job.status !== "done")
          .map((job) => (
            <li key={job.video_id} className="job" aria-live="polite">
              <span className="item-name">{videoName(job.video_id)}</span>
              <span className={job.status === "failed" ? "item-meta failed" : "item-meta"}>
                {JOB_TEXT[job.status]}
                {job.error && `: ${job.error}. Dosyayı yeniden yükleyebilirsin.`}
              </span>
            </li>
          ))}
        {videos.map((video) => (
          <li key={video.id}>
            <button
              className="item"
              aria-current={video.id === selectedId}
              onClick={() => onSelect(video.id)}
            >
              <span className="item-name">{videoName(video.id)}</span>
              <span className="item-meta">{clock(video.duration_s)}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
