export type Chapter = { start: number; end: number; title: string; description: string };

export type VideoSummary = {
  id: string;
  video: string;
  duration_s: number;
  language: string;
  summary: string;
  tags: string[];
};

export type VideoDetail = VideoSummary & { topics: string[]; chapters: Chapter[] };

export type Moment = {
  video_id: string;
  video: string;
  start: number;
  end: number;
  text: string;
  score: number;
  relevant: boolean;
};

export type Job = {
  video_id: string;
  status: "queued" | "transcribing" | "describing" | "done" | "failed";
  error: string | null;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch {
    throw new Error("Sunucuya ulaşılamıyor. API'nin çalıştığını kontrol et.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(
      typeof body?.detail === "string"
        ? body.detail
        : `Sunucu hatası (${response.status}). API'nin çalıştığını kontrol et.`,
    );
  }
  return response.json();
}

export const listVideos = () => request<VideoSummary[]>("/videos");

export const listJobs = () => request<Job[]>("/jobs");

export const getVideo = (id: string) =>
  request<VideoDetail>(`/videos/${encodeURIComponent(id)}`);

export const mediaUrl = (id: string) => `/api/videos/${encodeURIComponent(id)}/media`;

export function searchMoments(query: string, videoId: string | null) {
  const params = new URLSearchParams({ q: query });
  if (videoId) params.set("video_id", videoId);
  return request<Moment[]>(`/search?${params}`);
}

export function uploadVideo(file: File) {
  const body = new FormData();
  body.append("file", file);
  return request<Job>("/videos", { method: "POST", body });
}
