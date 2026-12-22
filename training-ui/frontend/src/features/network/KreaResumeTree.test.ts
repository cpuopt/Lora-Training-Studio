import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import { buildResumeTree, buildResumeTreeRows, type ResumeOption } from './resume-tree'
import KreaResumeTree from './KreaResumeTree.vue'

function makeSampleChoices(): ResumeOption[] {
  const main: ResumeOption[] = Array.from({ length: 10 }, (_, i) => ({
    name: i === 9 ? 'demo.safetensors' : `demo-${String(i + 1).padStart(6, '0')}.safetensors`,
    file: `/out/${i === 9 ? 'demo.safetensors' : `demo-${String(i + 1).padStart(6, '0')}.safetensors`}`,
    epoch: i + 1,
    steps: (i + 1) * 260,
    state: i + 1 >= 9 ? `/out/demo-${i + 1}-state` : null,
    outputName: 'demo',
    learningRate: '5e-05',
    lrScheduler: 'cosine_with_min_lr',
    finishedAt: 1000 + i * 100,
    modelHash: `hash_main_${i + 1}`,
  }))

  // Legacy branch without explicit parent metadata (inferred from main Ep10)
  const branch1: ResumeOption[] = Array.from({ length: 15 }, (_, i) => ({
    name: `demo-resume-10_2e_5-${String(i + 11).padStart(6, '0')}.safetensors`,
    file: `/out/demo-resume-10_2e_5-${String(i + 11).padStart(6, '0')}.safetensors`,
    epoch: i + 11,
    steps: (i + 11) * 260,
    state: i + 11 >= 24 ? `/out/b1-${i + 11}-state` : null,
    outputName: 'demo-resume-10_2e_5',
    learningRate: '2e-05',
    lrScheduler: 'constant',
    finishedAt: 3000 + i * 100,
    modelHash: `hash_b1_${i + 11}`,
  }))

  // New branch with explicit parentHash pointing to branch1 Ep22
  const branch2: ResumeOption[] = [{
    name: 'demo-resume-10_2e_5_22_1e_5-000023.safetensors',
    file: '/out/demo-resume-10_2e_5_22_1e_5-000023.safetensors',
    epoch: 23,
    steps: 5980,
    state: '/out/b2-23-state',
    outputName: 'demo-resume-10_2e_5_22_1e_5',
    learningRate: '1e-05',
    lrScheduler: 'constant',
    finishedAt: 9000,
    modelHash: 'hash_b2_23',
    parentCheckpoint: 'demo-resume-10_2e_5-000022.safetensors',
    parentHash: 'hash_b1_22',
    resumeMode: 'weights',
  }]

  return [...main, ...branch1, ...branch2]
}

describe('resume-tree model & KreaResumeTree', () => {
  it('resolves explicit parentHash and infers legacy branch lineage with continuous rail geometry', () => {
    const choices = makeSampleChoices()
    const model = buildResumeTree(choices)

    expect(model.branches.map(b => b.label)).toEqual(['主干', '10_2e_5', '10_2e_5_22_1e_5'])
    const b1 = model.branches.find(b => b.label === '10_2e_5')!
    const b2 = model.branches.find(b => b.label === '10_2e_5_22_1e_5')!
    expect(b1.parentEpoch).toBe(10)
    expect(b1.inferredParent).toBe(true)
    expect(b1.lane).toBe(1)

    expect(b2.parentEpoch).toBe(22)
    expect(b2.inferredParent).toBe(false)
    expect(b2.forkMode).toBe('weights')
    expect(b2.lane).toBe(2)

    const rows = buildResumeTreeRows(model, {
      selectedFile: '/out/demo-resume-10_2e_5_22_1e_5-000023.safetensors',
      stateOnly: false,
      expandedGroups: new Set(),
    })

    // Main Ep10 ends main branch, so it must carry forkOutChild to connect directly to 10_2e_5 branch row
    const ep10Idx = rows.findIndex(r => r.type === 'node' && r.node.file === '/out/demo.safetensors')
    const ep10 = rows[ep10Idx]!
    expect(ep10.type).toBe('node')
    if (ep10.type === 'node') {
      expect(ep10.connectBottom).toBe(false)
      expect(ep10.forkOutChild?.label).toBe('10_2e_5')
    }
    const b1Header = rows[ep10Idx + 1]!
    expect(b1Header.type).toBe('branch')
    if (b1Header.type === 'branch') {
      expect(b1Header.isForkCurve).toBe(true)
      expect(b1Header.parentLane).toBe(0)
    }

    // 10_2e_5_22_1e_5 forks directly under 10_2e_5 Ep22 while lane 1 passes vertically through to Ep23..25
    const b2HeaderIdx = rows.findIndex(r => r.type === 'branch' && r.branch.label === '10_2e_5_22_1e_5')
    expect(b2HeaderIdx).toBeGreaterThan(0)
    const prevRow = rows[b2HeaderIdx - 1]!
    expect(prevRow.type === 'node' && prevRow.node.epoch === 22).toBe(true)
    const b2Header = rows[b2HeaderIdx]!
    expect(b2Header.passLanes).toContain(1)

    // Consecutive non-key middle epochs are collapsed by default
    expect(rows.some(r => r.type === 'collapse')).toBe(true)
  })

  it('expands collapsed ranges, filters full-state checkpoints, and emits selection events', async () => {
    const choices = makeSampleChoices()
    const w = mount(KreaResumeTree, {
      props: {
        choices,
        selectedFile: '/out/demo-resume-10_2e_5_22_1e_5-000023.safetensors',
      },
    })

    expect(w.text()).toContain('10_2e_5_22_1e_5 / Ep 23')
    expect(w.findAll('.rt-collapse-row').length).toBeGreaterThan(0)

    // Expand first collapsed group
    await w.find('.rt-collapse-row').trigger('click')
    expect(w.text()).toContain('Ep 5')

    // Filter to full-state only
    await w.find('.rt-chip').trigger('click')
    expect(w.findAll('.rt-collapse-row').length).toBe(0)

    // Click Ep 9 node
    const ep9 = w.find('[data-resume-file="/out/demo-000009.safetensors"]')
    expect(ep9.exists()).toBe(true)
    await ep9.trigger('click')
    expect(w.emitted('select')?.[0]?.[0]).toMatchObject({ epoch: 9, file: '/out/demo-000009.safetensors' })

    // Clear selection
    await w.find('.rt-clear').trigger('click')
    expect(w.emitted('select')?.[1]?.[0]).toBeNull()
  })
})
