import { useEffect, useRef, useState } from "react";
import { mediaUrl } from "./api";

const AUDIO_FILE = /\.(mp3|wav|m4a)$/i;

export type SeekTarget = { videoId: string; start: number };

type Props = {
  videoId: string;
  fileName: string;
  target: SeekTarget | null;
  onTime: (seconds: number) => void;
};

export function Player({ videoId, fileName, target, onTime }: Props) {
  const media = useRef<HTMLVideoElement>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const element = media.current;
    if (!element || target?.videoId !== videoId) return;
    const seek = () => {
      element.currentTime = target.start;
      // Dar ekranda sonuçlar oynatıcının altında kalır, zaten görünüyorsa bir şey olmaz.
      element.scrollIntoView({ block: "nearest" });
      // Tarayıcı otomatik oynatmayı engelleyebilir, o zaman kullanıcı kendisi başlatır.
      element.play().catch(() => {});
    };
    if (element.readyState >= HTMLMediaElement.HAVE_METADATA) {
      seek();
      return;
    }
    element.addEventListener("loadedmetadata", seek, { once: true });
    return () => element.removeEventListener("loadedmetadata", seek);
  }, [target, videoId]);

  return (
    <div className="player">
      <video
        ref={media}
        className={AUDIO_FILE.test(fileName) ? "media media-audio" : "media"}
        src={mediaUrl(videoId)}
        controls
        preload="metadata"
        onTimeUpdate={(event) => onTime(event.currentTarget.currentTime)}
        onSeeking={(event) => onTime(event.currentTarget.currentTime)}
        onError={() => setFailed(true)}
      />
      {failed && (
        <p className="notice notice-error" role="alert">
          Tarayıcı bu dosyayı oynatamadı. MP4 (H.264) olarak yüklemeyi dene.
        </p>
      )}
    </div>
  );
}
