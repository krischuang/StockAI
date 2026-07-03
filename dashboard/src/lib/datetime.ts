/**
 * All timestamps in the dashboard are displayed in Australia/Sydney time,
 * regardless of the viewer's browser/system timezone.
 */
const SYDNEY_TZ = "Australia/Sydney";

function toDate(value: string | number | Date): Date {
  return value instanceof Date ? value : new Date(value);
}

export function formatSydneyDateTime(
  value: string | number | Date,
  opts?: Intl.DateTimeFormatOptions
): string {
  return new Intl.DateTimeFormat("en-AU", {
    timeZone: SYDNEY_TZ,
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    ...opts,
  }).format(toDate(value));
}

export function formatSydneyDate(
  value: string | number | Date,
  opts?: Intl.DateTimeFormatOptions
): string {
  return new Intl.DateTimeFormat("en-AU", {
    timeZone: SYDNEY_TZ,
    year: "numeric",
    month: "short",
    day: "numeric",
    ...opts,
  }).format(toDate(value));
}

export function formatSydneyTime(
  value: string | number | Date,
  opts?: Intl.DateTimeFormatOptions
): string {
  return new Intl.DateTimeFormat("en-AU", {
    timeZone: SYDNEY_TZ,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    ...opts,
  }).format(toDate(value));
}

export function formatSydneyDateTimeShort(value: string | number | Date): string {
  return new Intl.DateTimeFormat("en-AU", {
    timeZone: SYDNEY_TZ,
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(toDate(value));
}

/** Today's calendar date in Sydney, as YYYY-MM-DD (for <input type="date"> defaults). */
export function todaySydneyISODate(): string {
  return new Intl.DateTimeFormat("en-CA", {
    timeZone: SYDNEY_TZ,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).format(new Date());
}

/** Sydney calendar date N years before today, as YYYY-MM-DD. */
export function sydneyISODateYearsAgo(n: number): string {
  const [y, m, d] = todaySydneyISODate().split("-");
  return `${Number(y) - n}-${m}-${d}`;
}

/** Current Sydney time bucketed to the minute, as "YYYY-MM-DDTHH:mm" (for chart tick keys). */
export function sydneyMinuteBucket(): string {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: SYDNEY_TZ,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).formatToParts(new Date());
  const get = (t: string) => parts.find((p) => p.type === t)?.value ?? "00";
  return `${get("year")}-${get("month")}-${get("day")}T${get("hour")}:${get("minute")}`;
}
