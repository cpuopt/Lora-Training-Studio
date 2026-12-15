// Serialize writes so a slow response cannot overwrite a newer edit on disk.
export function configAutosave(write: () => Promise<void>, failed: (error: unknown) => void, delay = 350) {
  let revision = 0, saved = 0
  let timer: ReturnType<typeof setTimeout> | undefined
  let flight: Promise<void> | null = null
  function changed() {
    revision++
    clearTimeout(timer)
    timer = setTimeout(() => { void flush().catch(failed) }, delay)
  }
  async function flush(): Promise<void> {
    clearTimeout(timer)
    if (flight) { await flight; return flush() }
    if (saved === revision) return
    const writing = revision
    flight = write().then(() => { saved = writing })
    try { await flight } finally { flight = null }
    if (saved !== revision) await flush()
  }
  function clearTimer() { clearTimeout(timer) }
  return { changed, flush, clearTimer, dirty: () => revision !== saved }
}
