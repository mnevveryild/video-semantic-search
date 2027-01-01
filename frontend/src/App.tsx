import { type FormEvent, useEffect, useRef, useState } from "react";
import {
  getVideo,
  type Job,
  listJobs,
  listVideos,
  type Moment,
  searchMoments,
  uploadVideo,
  type VideoDetail,
  type VideoSummary,
} from "./api";
import { clock, videoName } from "./format";
import { Library } from "./Library";
import { Player, type SeekTarget } from "./Player";
import { Results } from "./Results";
import { Timeline } from "./Timeline";

const POLL_MS = 3000;

export function App() {
  const [videos, setVideos] = useState<VideoSummary[] | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<VideoDetail | null>(null);
  const [target, setTarget] = useState<SeekTarget | null>(null);
  const [time, setTime] = useState(0);
  const [input, setInput] = useState("");
  const [onlyThis, setOnlyThis] = useState(false);
  const [found, setFound] = useState<{ query: string; moments: Moment[] } | null>(null);
  const [showAll, setShowAll] = useState(false);
  const [searching, setSearching] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const searchCount = useRef(0);

  const activeJobs = jobs.filter((job) => job.status !== "done" && job.status !== "failed");
  const doneJobs = jobs.filter((job) => job.status === "done").length;

  function fail(problem: unknown) {
    setError(problem instanceof Error ? problem.message : String(problem));
  }

  useEffect(() => {
    listJobs().then(setJobs).catch(fail);
  }, []);

  // Bir iş bitince liste yenilenir ve yeni video görünür.
  useEffect(() => {
    listVideos()
      .then((loaded) => {
        setVideos(loaded);
        setSelectedId((current) => current ?? loaded[0]?.id ?? null);
      })
      .catch(fail);
  }, [doneJobs]);

  useEffect(() => {
    if (activeJobs.length === 0) return;
    const timer = setInterval(() => listJobs().then(setJobs).catch(fail), POLL_MS);
    return () => clearInterval(timer);
  }, [activeJobs.length]);

  useEffect(() => {
    if (!selectedId) return;
    let stale = false;
    setTime(0);
    getVideo(selectedId)
      .then((loaded) => !stale && setDetail(loaded))
      .catch((problem) => !stale && fail(problem));
    return () => {
      stale = true;
    };
  }, [selectedId]);

  function open(videoId: string, start: number) {
    setSelectedId(videoId);
    setTarget({ videoId, start });
  }

  async function search(query: string) {
    const text = query.trim();
    if (text.length < 2) return;
    const current = ++searchCount.current;
    setSearching(true);
    setError(null);
    try {
      const moments = await searchMoments(text, onlyThis ? selectedId : null);
      // Yavaş gelen eski cevap yenisinin üstüne yazmasın.
      if (current === searchCount.current) {
        setFound({ query: text, moments });
        setShowAll(false);
      }
    } catch (problem) {
      if (current === searchCount.current) fail(problem);
    } finally {
      if (current === searchCount.current) setSearching(false);
    }
  }

  async function upload(file: File) {
    setUploading(true);
    setError(null);
    try {
      await uploadVideo(file);
      setJobs(await listJobs());
    } catch (problem) {
      fail(problem);
    } finally {
      setUploading(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    search(input);
  }

  const shown = detail?.id === selectedId ? detail : null;
  const visible = (found?.moments ?? []).filter((m) => showAll || m.relevant);

  return (
    <div className="page">
      <header className="top">
        <h1>An Bul</h1>
        <form className="search" role="search" onSubmit={submit}>
          <input
            type="search"
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder="Videoda ne konuşuluyordu?"
            aria-label="Videolarda ara"
            maxLength={300}
          />
          <button type="submit" disabled={searching || input.trim().length < 2}>
            {searching ? "Aranıyor…" : "Ara"}
          </button>
          <label className="scope">
            <input
              type="checkbox"
              checked={onlyThis}
              disabled={!selectedId}
              onChange={(event) => setOnlyThis(event.target.checked)}
            />
            Yalnızca açık videoda
          </label>
        </form>
      </header>

      {error && (
        <p className="notice notice-error" role="alert">
          {error}
        </p>
      )}

      <div className="layout">
        <main className="stage">
          {shown && (
            <>
              <Player
                key={shown.id}
                videoId={shown.id}
                fileName={shown.video}
                target={target}
                onTime={setTime}
              />
              <Timeline
                duration={shown.duration_s}
                time={time}
                chapters={shown.chapters}
                moments={visible.filter((m) => m.video_id === shown.id)}
                onSeek={(start) => open(shown.id, start)}
              />
              <h2 className="video-name">{videoName(shown.id)}</h2>
              <p className="summary">{shown.summary}</p>
              <ul className="tags" aria-label="Etiketler">
                {shown.tags.map((tag) => (
                  <li key={tag}>
                    <button
                      onClick={() => {
                        setInput(tag);
                        search(tag);
                      }}
                    >
                      {tag}
                    </button>
                  </li>
                ))}
              </ul>
              <p className="topics">Konular: {shown.topics.join(", ")}</p>
            </>
          )}
          {videos?.length === 0 && (
            <div className="empty">
              <h2>Henüz video yok</h2>
              <p>
                Bir video veya ses kaydı yükle. Konuşmalar yazıya dökülünce içinde arama
                yapabilirsin.
              </p>
            </div>
          )}
        </main>

        <aside className="side">
          {found && (
            <Results
              query={found.query}
              moments={visible}
              hiddenCount={found.moments.length - visible.length}
              onShowAll={() => setShowAll(true)}
              onOpen={(moment) => open(moment.video_id, moment.start)}
              onClear={() => {
                setFound(null);
                setInput("");
              }}
            />
          )}
          {!found && shown && (
            <section aria-labelledby="chapters-title">
              <h2 id="chapters-title">Bölümler</h2>
              <ol className="chapters">
                {shown.chapters.map((chapter) => (
                  <li key={chapter.start}>
                    <button
                      className="chapter"
                      onClick={() => open(shown.id, chapter.start)}
                    >
                      <span className="time">{clock(chapter.start)}</span>
                      <span>
                        <span className="item-name">{chapter.title}</span>
                        <span className="item-meta">{chapter.description}</span>
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            </section>
          )}
          <Library
            videos={videos ?? []}
            jobs={jobs}
            selectedId={selectedId}
            uploading={uploading}
            onSelect={setSelectedId}
            onUpload={upload}
          />
        </aside>
      </div>
    </div>
  );
}
