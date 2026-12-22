export interface ResumeOption {
  name: string
  file: string
  epoch: number
  steps: number
  state: string | null
  outputName?: string | null
  learningRate?: string | null
  lrScheduler?: string | null
  finishedAt?: number | null
  modelHash?: string | null
  parentCheckpoint?: string | null
  parentHash?: string | null
  parentOutputName?: string | null
  resumeMode?: 'full' | 'weights' | null
}

export interface ResumeBranch {
  id: string
  label: string
  shortName: string
  isResumeBranch: boolean
  lane: number
  lr: string | null
  scheduler: string | null
  parentBranchId: string | null
  parentFile: string | null
  parentEpoch: number | null
  forkMode: 'full' | 'weights'
  inferredParent: boolean
  forkText: string | null
  nodes: ResumeOption[]
}

export type ResumeTreeRow =
  | {
      type: 'branch'
      key: string
      branch: ResumeBranch
      height: number
      passLanes: number[]
      isForkCurve: boolean
      parentLane: number | null
      forkMode: 'full' | 'weights'
    }
  | {
      type: 'collapse'
      key: string
      branch: ResumeBranch
      groupId: string
      nodes: ResumeOption[]
      height: number
      passLanes: number[]
    }
  | {
      type: 'node'
      key: string
      branch: ResumeBranch
      node: ResumeOption
      height: number
      passLanes: number[]
      connectTop: boolean
      connectBottom: boolean
      forkOutChild: ResumeBranch | null
      isForked: boolean
    }

export interface ResumeTreeModel {
  branches: ResumeBranch[]
  roots: ResumeBranch[]
  maxLane: number
  railWidth: number
  stateCount: number
  totalCount: number
}

const LANE_COLORS = ['var(--rt-rail-0)', 'var(--rt-rail-1)', 'var(--rt-rail-2)', 'var(--rt-rail-3)']

export function laneColor(lane: number): string {
  return LANE_COLORS[lane % LANE_COLORS.length]!
}

export function laneX(lane: number): number {
  return 12 + lane * 14
}

export function deriveBranchKey(opt: ResumeOption): string {
  if (opt.outputName && opt.outputName.trim()) return opt.outputName.trim()
  return opt.name
    .replace(/\.safetensors$/i, '')
    .replace(/-(?:step)?\d+$/, '')
}

function splitBranchName(branchKey: string): { isResumeBranch: boolean; shortName: string } {
  const idx = branchKey.indexOf('-resume-')
  if (idx >= 0) {
    const suffix = branchKey.slice(idx + '-resume-'.length)
    return { isResumeBranch: true, shortName: suffix || branchKey }
  }
  return { isResumeBranch: false, shortName: branchKey }
}

function shortScheduler(s: string | null | undefined): string | null {
  if (!s) return null
  if (s === 'cosine_with_min_lr') return 'cosine_min'
  if (s === 'cosine_with_restarts') return 'cosine_rst'
  return s
}

function formatLr(lr: string | null | undefined): string | null {
  if (!lr) return null
  const num = Number(lr)
  if (!Number.isFinite(num) || num <= 0) return lr
  if (num < 1e-2) return num.toExponential().replace(/e-0?(\d+)/, 'e-$1').replace(/\.0+e/, 'e')
  return String(num)
}

function isDescendant(branchMap: Map<string, ResumeBranch>, candidateId: string, ancestorId: string): boolean {
  let cur: string | null = candidateId
  const seen = new Set<string>()
  while (cur && !seen.has(cur)) {
    if (cur === ancestorId) return true
    seen.add(cur)
    cur = branchMap.get(cur)?.parentBranchId ?? null
  }
  return false
}

export function buildResumeTree(options: ResumeOption[]): ResumeTreeModel {
  if (!options.length) {
    return { branches: [], roots: [], maxLane: 0, railWidth: 44, stateCount: 0, totalCount: 0 }
  }

  const grouped = new Map<string, ResumeOption[]>()
  for (const opt of options) {
    const key = deriveBranchKey(opt)
    const list = grouped.get(key)
    if (list) list.push(opt)
    else grouped.set(key, [opt])
  }

  const nonResumeKeys = [...grouped.keys()].filter(k => !splitBranchName(k).isResumeBranch)
  const branchMap = new Map<string, ResumeBranch>()
  const byHash = new Map<string, { branchId: string; node: ResumeOption }>()
  const byName = new Map<string, { branchId: string; node: ResumeOption }>()

  for (const [id, rawNodes] of grouped.entries()) {
    const nodes = [...rawNodes].sort((a, b) => a.epoch - b.epoch || a.steps - b.steps || a.name.localeCompare(b.name))
    const { isResumeBranch, shortName } = splitBranchName(id)
    const label = !isResumeBranch && nonResumeKeys.length === 1 ? '主干' : shortName
    const latest = nodes[nodes.length - 1]!
    const branch: ResumeBranch = {
      id,
      label,
      shortName,
      isResumeBranch,
      lane: 0,
      lr: formatLr(latest.learningRate),
      scheduler: shortScheduler(latest.lrScheduler),
      parentBranchId: null,
      parentFile: null,
      parentEpoch: null,
      forkMode: 'weights',
      inferredParent: false,
      forkText: null,
      nodes,
    }
    branchMap.set(id, branch)
    for (const node of nodes) {
      if (node.modelHash) byHash.set(node.modelHash, { branchId: id, node })
      byName.set(node.name, { branchId: id, node })
    }
  }

  // Sort branches chronologically by earliest epoch / finishedAt so parent lookup is stable
  const allBranches = [...branchMap.values()].sort((a, b) => {
    if (a.isResumeBranch !== b.isResumeBranch) return a.isResumeBranch ? 1 : -1
    const aFirst = a.nodes[0]!
    const bFirst = b.nodes[0]!
    return aFirst.epoch - bFirst.epoch || (aFirst.finishedAt ?? 0) - (bFirst.finishedAt ?? 0) || a.id.localeCompare(b.id)
  })

  // Resolve parent links: explicit metadata first, heuristic fallback for legacy checkpoints
  for (const branch of allBranches) {
    const first = branch.nodes[0]!
    let hit: { branchId: string; node: ResumeOption } | undefined
    let explicit = false

    // 1. Explicit parentHash / parentCheckpoint (check earliest node that carries lineage)
    const lineageNode = branch.nodes.find(n => n.parentHash || n.parentCheckpoint)
    if (lineageNode) {
      if (lineageNode.parentHash) hit = byHash.get(lineageNode.parentHash)
      if (!hit && lineageNode.parentCheckpoint) hit = byName.get(lineageNode.parentCheckpoint)
      if (hit && hit.branchId !== branch.id && !isDescendant(branchMap, hit.branchId, branch.id)) {
        explicit = true
        branch.forkMode = lineageNode.resumeMode ?? 'weights'
      } else {
        hit = undefined
      }
    }

    // 2. Heuristic fallback for legacy checkpoints without explicit parent metadata
    if (!hit && branch.isResumeBranch) {
      const targetEp = first.epoch - 1
      let bestScore = -Infinity
      for (const other of allBranches) {
        if (other.id === branch.id || isDescendant(branchMap, other.id, branch.id)) continue
        // Find exact targetEp or highest epoch < first.epoch
        const exact = other.nodes.find(n => n.epoch === targetEp)
        const earlier = exact ?? [...other.nodes].reverse().find(n => n.epoch < first.epoch && n.steps <= first.steps)
        if (!earlier) continue

        let score = 0
        if (earlier.epoch === targetEp) score += 100
        else score += Math.max(0, 60 - (first.epoch - earlier.epoch) * 5)

        if (other.isResumeBranch && branch.shortName.startsWith(other.shortName + '_')) score += 80
        else if (!other.isResumeBranch) score += 20

        if (earlier.finishedAt && first.finishedAt) {
          if (earlier.finishedAt <= first.finishedAt) score += 30
          else score -= 40
        }
        if (score > bestScore) {
          bestScore = score
          hit = { branchId: other.id, node: earlier }
        }
      }
      if (hit) {
        branch.inferredParent = true
        branch.forkMode = 'weights'
      }
    }

    if (hit) {
      const parent = branchMap.get(hit.branchId)!
      branch.parentBranchId = parent.id
      branch.parentFile = hit.node.file
      branch.parentEpoch = hit.node.epoch
      const modeTag = explicit ? (branch.forkMode === 'full' ? '完整' : '仅权重') : '推断'
      branch.forkText = `${parent.label} Ep${hit.node.epoch} · ${modeTag}`
    }
  }

  // Assign lanes top-down from roots
  const roots = allBranches.filter(b => b.parentBranchId === null)
  let maxLane = 0
  const assignLane = (branch: ResumeBranch, lane: number) => {
    branch.lane = lane
    if (lane > maxLane) maxLane = lane
    const children = allBranches.filter(b => b.parentBranchId === branch.id)
    for (const child of children) assignLane(child, lane + 1)
  }
  for (const root of roots) assignLane(root, 0)

  const stateCount = options.filter(o => !!o.state).length
  return {
    branches: allBranches,
    roots,
    maxLane,
    railWidth: Math.max(44, 24 + maxLane * 14),
    stateCount,
    totalCount: options.length,
  }
}

export function buildResumeTreeRows(
  model: ResumeTreeModel,
  opts: {
    selectedFile: string
    stateOnly: boolean
    expandedGroups: ReadonlySet<string>
  },
): ResumeTreeRow[] {
  const { selectedFile, stateOnly, expandedGroups } = opts
  const childrenByParentFile = new Map<string, ResumeBranch[]>()
  for (const b of model.branches) {
    if (!b.parentFile) continue
    const list = childrenByParentFile.get(b.parentFile)
    if (list) list.push(b)
    else childrenByParentFile.set(b.parentFile, [b])
  }

  const branchHasVisibleDescendant = (branch: ResumeBranch): boolean => {
    if (!stateOnly) return branch.nodes.length > 0
    if (branch.nodes.some(n => !!n.state || n.file === selectedFile)) return true
    for (const n of branch.nodes) {
      const kids = childrenByParentFile.get(n.file) || []
      if (kids.some(branchHasVisibleDescendant)) return true
    }
    return false
  }

  const walk = (branch: ResumeBranch, passLanes: number[]): ResumeTreeRow[] => {
    const visibleNodes = branch.nodes.filter(n => {
      if (!stateOnly) return true
      if (n.state || n.file === selectedFile) return true
      return (childrenByParentFile.get(n.file) || []).some(branchHasVisibleDescendant)
    })
    if (!visibleNodes.length) return []

    const rows: ResumeTreeRow[] = []
    const parentBranch = branch.parentBranchId ? model.branches.find(b => b.id === branch.parentBranchId) ?? null : null
    rows.push({
      type: 'branch',
      key: `branch:${branch.id}`,
      branch,
      height: 30,
      passLanes: [...passLanes],
      isForkCurve: parentBranch !== null,
      parentLane: parentBranch ? parentBranch.lane : null,
      forkMode: branch.forkMode,
    })

    const isKey = visibleNodes.map((n, idx) =>
      stateOnly ||
      idx === 0 ||
      idx === visibleNodes.length - 1 ||
      !!n.state ||
      n.file === selectedFile ||
      (childrenByParentFile.get(n.file)?.length ?? 0) > 0,
    )

    type Chunk = { type: 'group'; id: string; nodes: ResumeOption[] } | { type: 'node'; node: ResumeOption }
    const chunks: Chunk[] = []
    let buf: ResumeOption[] = []
    visibleNodes.forEach((n, idx) => {
      if (isKey[idx]) {
        if (buf.length >= 2) {
          chunks.push({ type: 'group', id: `${branch.id}:${buf[0]!.epoch}-${buf[buf.length - 1]!.epoch}`, nodes: buf })
        } else {
          buf.forEach(x => chunks.push({ type: 'node', node: x }))
        }
        buf = []
        chunks.push({ type: 'node', node: n })
      } else {
        buf.push(n)
      }
    })
    if (buf.length) buf.forEach(x => chunks.push({ type: 'node', node: x }))

    chunks.forEach((chunk, cIdx) => {
      const isLastChunk = cIdx === chunks.length - 1
      if (chunk.type === 'group' && !expandedGroups.has(chunk.id)) {
        rows.push({
          type: 'collapse',
          key: `collapse:${chunk.id}`,
          branch,
          groupId: chunk.id,
          nodes: chunk.nodes,
          height: 32,
          passLanes: [...passLanes],
        })
        return
      }

      const list = chunk.type === 'group' ? chunk.nodes : [chunk.node]
      list.forEach((node, nIdx) => {
        const isFirstVisible = cIdx === 0 && nIdx === 0
        const hasMoreInBranch = !(isLastChunk && nIdx === list.length - 1)
        const kids = childrenByParentFile.get(node.file) || []
        const renderedKids: Array<{ child: ResumeBranch; rows: ResumeTreeRow[] }> = []

        kids.forEach((cb, kIdx) => {
          // Keep current branch's lane passing through if branch continues OR more sibling forks follow
          const hasSiblingAfter = kIdx < kids.length - 1
          const nextPass = hasMoreInBranch || hasSiblingAfter ? [...passLanes, branch.lane] : [...passLanes]
          const cr = walk(cb, nextPass)
          if (cr.length) renderedKids.push({ child: cb, rows: cr })
        })

        rows.push({
          type: 'node',
          key: `node:${node.file}`,
          branch,
          node,
          height: 38,
          passLanes: [...passLanes],
          connectTop: parentBranch !== null || !isFirstVisible,
          connectBottom: hasMoreInBranch,
          forkOutChild: renderedKids[0]?.child ?? null,
          isForked: kids.length > 0,
        })

        for (const { rows: childRows } of renderedKids) {
          rows.push(...childRows)
        }
      })
    })

    return rows
  }

  const allRows: ResumeTreeRow[] = []
  for (const root of model.roots) {
    allRows.push(...walk(root, []))
  }
  return allRows
}
