import * as mod from '../../../../shared/annotation-placeholders.js'

export interface PlaceholderEntry {
  name: string
  systemCount: number
  userCount: number
  totalCount: number
}

interface PlaceholderApi {
  BUILTIN_PLACEHOLDERS: string[]
  extractPlaceholders: (systemPrompt?: string, userPrompt?: string) => PlaceholderEntry[]
  missingPlaceholders: (systemPrompt?: string, userPrompt?: string, values?: Record<string, string>) => string[]
  renderPrompt: (template?: string, values?: Record<string, string>, builtins?: Record<string, string>) => string
}

const legacy = globalThis as any
const api: PlaceholderApi = (mod as any).default || legacy.AnnotationPlaceholders

export const BUILTIN_PLACEHOLDERS = api.BUILTIN_PLACEHOLDERS
export const extractPlaceholders = api.extractPlaceholders
export const missingPlaceholders = api.missingPlaceholders
export const renderPrompt = api.renderPrompt
