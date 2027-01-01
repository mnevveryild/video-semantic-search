export function clock(seconds: number): string {
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const rest = String(total % 60).padStart(2, "0");
  return hours > 0
    ? `${hours}:${String(minutes).padStart(2, "0")}:${rest}`
    : `${minutes}:${rest}`;
}

/** "dogu-ekspresi" kimliğini okunur bir ada çevirir. */
export function videoName(id: string): string {
  const words = id.replaceAll("-", " ");
  return words.charAt(0).toLocaleUpperCase("tr") + words.slice(1);
}
