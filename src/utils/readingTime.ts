const WORDS_PER_MINUTE = 200;

/** Estimated reading time in whole minutes (minimum 1) for a Markdown body. */
export function readingTime(body: string | undefined): number {
	const words = (body ?? '').trim().split(/\s+/).filter(Boolean).length;
	return Math.max(1, Math.round(words / WORDS_PER_MINUTE));
}
