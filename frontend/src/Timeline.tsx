import type { Chapter, Moment } from "./api";
import { clock } from "./format";

type Props = {
  duration: number;
  time: number;
  chapters: Chapter[];
  moments: Moment[];
  onSeek: (start: number) => void;
};

export function Timeline({ duration, time, chapters, moments, onSeek }: Props) {
  const percent = (seconds: number) => `${Math.min(100, (seconds / duration) * 100)}%`;

  return (
    <div className="timeline" role="group" aria-label="Zaman çizgisi">
      <div className="timeline-marks">
        {moments.map((moment) => (
          <button
            key={moment.start}
            className="mark"
            style={{ left: percent(moment.start) }}
            onClick={() => onSeek(moment.start)}
            aria-label={`Arama sonucu, ${clock(moment.start)}`}
            title={`${clock(moment.start)} ${moment.text}`}
          />
        ))}
      </div>
      <div className="timeline-track">
        {chapters.map((chapter, index) => {
          const next = chapters[index + 1]?.start ?? duration;
          const active = time >= chapter.start && time < next;
          return (
            <button
              key={chapter.start}
              className={active ? "span span-active" : "span"}
              style={{
                left: percent(chapter.start),
                width: `calc(${percent(next - chapter.start)} - 3px)`,
              }}
              onClick={() => onSeek(chapter.start)}
              title={`${clock(chapter.start)} ${chapter.title}`}
            >
              {chapter.title}
            </button>
          );
        })}
        <div className="playhead" style={{ left: percent(time) }} />
      </div>
    </div>
  );
}
