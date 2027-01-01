import type { Moment } from "./api";
import { clock, videoName } from "./format";

type Props = {
  query: string;
  moments: Moment[];
  hiddenCount: number;
  onShowAll: () => void;
  onOpen: (moment: Moment) => void;
  onClear: () => void;
};

export function Results({
  query,
  moments,
  hiddenCount,
  onShowAll,
  onOpen,
  onClear,
}: Props) {
  return (
    <section className="results" aria-labelledby="results-title">
      <div className="results-head">
        <h2 id="results-title">“{query}” için bulunan anlar</h2>
        <button className="link" onClick={onClear}>
          Aramayı temizle
        </button>
      </div>
      {moments.length === 0 && (
        <p className="notice">
          {hiddenCount > 0
            ? "Videolarda bu konuda bir an bulunamadı. Farklı kelimelerle deneyebilirsin."
            : "Aranacak konuşma yok. Önce bir video yükle."}
        </p>
      )}
      <ol className="moments">
        {moments.map((moment) => (
          <li key={`${moment.video_id}-${moment.start}`}>
            <button className="moment" onClick={() => onOpen(moment)}>
              <span className="time">{clock(moment.start)}</span>
              <span className="moment-body">
                <span className="moment-text">{moment.text}</span>
                <span className="item-meta">{videoName(moment.video_id)}</span>
              </span>
            </button>
          </li>
        ))}
      </ol>
      {hiddenCount > 0 && (
        <button className="link" onClick={onShowAll}>
          Daha az benzeyen {hiddenCount} anı göster
        </button>
      )}
    </section>
  );
}
