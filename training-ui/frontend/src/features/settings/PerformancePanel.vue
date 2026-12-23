<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Table, TableBody, TableCaption, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { api } from '@/services/api'

const environment = ref('anima-lumina')
const gpu = ref(0)
const size = ref('all')
const task = ref<any>(null)
const repeats = ref<number | string>(5)
const validRepeats = computed(
  () => typeof repeats.value === 'number' && Number.isInteger(repeats.value) && repeats.value >= 1 && repeats.value <= 50,
)
const busy = ref(false)
const blocked = ref(false)
const pending = ref(false)
const error = ref('')

const labels: Record<string, string> = {
  running: '测试中',
  stopping: '停止中',
  stopped: '已停止',
  completed: '已完成',
  failed: '失败',
  skipped: '不支持 / 已跳过',
}

let timer: ReturnType<typeof setTimeout> | undefined
let disposed = false
const controller = new AbortController()

async function poll() {
  try {
    const r = await api('/api/benchmarks/tensor', { signal: controller.signal })
    if (disposed) return
    task.value = r.task
    busy.value = r.busy
    blocked.value = r.blocked
  } catch (e: any) {
    if (!disposed) error.value = e.message
  } finally {
    if (!disposed) timer = setTimeout(poll, 1500)
  }
}

async function start() {
  if (!validRepeats.value) {
    error.value = '测试轮数必须为 1–50 的整数'
    return
  }
  pending.value = true
  error.value = ''
  try {
    task.value = await api('/api/benchmarks/tensor', {
      method: 'POST',
      body: {
        environment: environment.value,
        gpu: Number(gpu.value),
        sizes: size.value === 'all' ? [2048, 4096, 8192] : [Number(size.value)],
        repeats: repeats.value,
      },
    })
    busy.value = true
  } catch (e: any) {
    error.value = e.message
  } finally {
    pending.value = false
  }
}

async function stop() {
  pending.value = true
  try {
    task.value = await api('/api/benchmarks/tensor/stop', { method: 'POST' })
  } catch (e: any) {
    error.value = e.message
  } finally {
    pending.value = false
  }
}

function download() {
  const url = URL.createObjectURL(new Blob([JSON.stringify(task.value, null, 2)], { type: 'application/json' }))
  const a = document.createElement('a')
  a.href = url
  a.download = 'tensor-benchmark.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function number(value: any) {
  return typeof value === 'number' ? value.toFixed(2) : '—'
}

onMounted(poll)
onBeforeUnmount(() => {
  disposed = true
  controller.abort()
  clearTimeout(timer)
})
</script>

<template>
  <section class="flex flex-col gap-4" aria-label="性能测试">
    <Card class="gap-4 py-4">
      <CardHeader class="px-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex flex-col gap-1">
            <CardTitle class="text-sm">性能测试 · GPU 张量计算</CardTitle>
            <CardDescription class="text-xs">
              PyTorch / cuBLAS 稠密 GEMM，覆盖 BF16、FP16、TF32、FP32（IEEE 基线）、FP8 与 INT8。预热 10 次，CUDA Event 计时，多轮耗时取算术平均；吞吐量 = 2 × N³ / 平均秒数 / 10¹²，浮点使用 TFLOPS，INT8 使用 TOPS，同时保留中位数。每轮自适应 5–200 次，不包含分配和数据传输。
            </CardDescription>
          </div>
          <Badge v-if="task" :variant="task.status === 'completed' ? 'secondary' : 'outline'">
            {{ labels[task.status] || task.status }}
          </Badge>
        </div>
      </CardHeader>

      <CardContent class="flex flex-col gap-3 px-4">
        <div class="flex flex-wrap items-end gap-3">
          <label class="flex flex-col gap-1 text-xs text-muted-foreground">
            模型环境
            <select v-model="environment" class="st-select w-40" :disabled="busy || pending">
              <option value="anima-lumina">Anima / Lumina</option>
              <option value="krea2">Krea 2</option>
              <option value="moss">MOSS-Image</option>
            </select>
          </label>
          <label class="flex flex-col gap-1 text-xs text-muted-foreground">
            GPU 编号（CUDA 逻辑编号）
            <Input v-model.number="gpu" type="number" min="0" max="63" class="h-8 w-36 font-mono text-xs" :disabled="busy || pending" />
          </label>
          <label class="flex flex-col gap-1 text-xs text-muted-foreground">
            矩阵规模 N
            <select v-model="size" class="st-select w-44 font-mono" :disabled="busy || pending">
              <option value="all">2048 / 4096 / 8192</option>
              <option v-for="n in [2048, 4096, 8192]" :key="n" :value="String(n)">{{ n }} × {{ n }}</option>
            </select>
          </label>
          <label class="flex flex-col gap-1 text-xs text-muted-foreground">
            测试轮数
            <Input
              v-model.number="repeats"
              aria-describedby="benchmark-rounds-help"
              type="number"
              min="1"
              max="50"
              step="1"
              class="h-8 w-24 font-mono text-xs"
              :disabled="busy || pending"
            />
          </label>
          <Button size="sm" :disabled="busy || pending || blocked || !validRepeats" @click="start">开始性能测试</Button>
          <Button v-if="busy" size="sm" variant="outline" :disabled="pending || task?.status === 'stopping'" @click="stop">停止测试</Button>
          <Button v-if="task" size="sm" variant="outline" @click="download">导出 JSON</Button>
        </div>

        <p id="benchmark-rounds-help" class="m-0 text-xs text-muted-foreground">
          默认 5 轮，每种精度与矩阵规模分别取平均。可输入 1–50 的整数；需要更稳定的比较可设为 10 轮，耗时随轮数增加。
        </p>

        <Alert v-if="!validRepeats" variant="destructive">
          <AlertDescription>测试轮数必须为 1–50 的整数</AlertDescription>
        </Alert>
        <Alert v-if="blocked">
          <AlertDescription>训练、采样或环境操作正在运行，暂时无法开始测试。</AlertDescription>
        </Alert>
        <Alert v-if="error || task?.error" variant="destructive">
          <AlertDescription class="whitespace-pre-wrap">{{ error || task?.error }}</AlertDescription>
        </Alert>

        <p v-if="task" role="status" class="m-0 text-xs font-medium text-foreground">
          {{ labels[task.status] || task.status }} · {{ task.results?.length || 0 }} / {{ (task.sizes?.length || 0) * (task.modes?.length || 6) }} 项 · 每项 {{ task.repeats || 5 }} 轮<span v-if="task.progress"> · {{ task.progress.mode.toUpperCase() }} / N={{ task.progress.size }}<span v-if="task.progress.round"> · 第 {{ task.progress.round }} / {{ task.progress.repeats }} 轮</span></span>
        </p>
        <p v-if="task?.metadata" class="m-0 font-mono text-xs text-muted-foreground">
          {{ task.metadata.gpu }} · {{ number(task.metadata.vram_bytes / 1024 ** 3) }} GiB · SM {{ task.metadata.capability.join('.') }} · PyTorch {{ task.metadata.torch }} · CUDA {{ task.metadata.cuda }} · Python {{ task.metadata.python }}
        </p>

        <div v-if="task?.results?.length" class="rounded-md border">
          <Table class="font-mono text-xs">
            <TableCaption class="px-3 pb-2 text-left text-xs">
              {{ task.started }} · {{ task.environment }} · GPU {{ task.gpu }} · 每项 {{ task.repeats || 5 }} 轮 · 方阵 A × B = C（各 N × N）
            </TableCaption>
            <TableHeader>
              <TableRow>
                <TableHead>精度</TableHead>
                <TableHead>N</TableHead>
                <TableHead>吞吐量（平均耗时）</TableHead>
                <TableHead>平均耗时 ms</TableHead>
                <TableHead>中位耗时 ms</TableHead>
                <TableHead>范围 ms</TableHead>
                <TableHead>轮数 × 每轮次数</TableHead>
                <TableHead>状态 / 原因</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              <TableRow v-for="r in task.results" :key="`${r.mode}-${r.size}`">
                <TableCell class="font-medium">{{ r.mode === 'fp8' ? 'FP8 E4M3' : r.mode.toUpperCase() }}</TableCell>
                <TableCell>{{ r.size }}</TableCell>
                <TableCell class="font-semibold">
                  {{ number(r.throughput ?? r.tops ?? r.tflops) }}
                  <span v-if="r.status === 'completed'">{{ r.unit || (r.mode === 'int8' ? 'TOPS' : 'TFLOPS') }}</span>
                </TableCell>
                <TableCell>{{ number(r.mean_ms) }}</TableCell>
                <TableCell>{{ number(r.median_ms) }}</TableCell>
                <TableCell>{{ number(r.min_ms) }} – {{ number(r.max_ms) }}</TableCell>
                <TableCell>{{ r.repeats || '—' }} × {{ r.iterations || '—' }}</TableCell>
                <TableCell class="font-sans whitespace-normal break-words">
                  {{ labels[r.status] || r.status }}<span v-if="r.reason">：{{ r.reason }}</span>
                </TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>

        <div class="flex flex-col gap-1 text-xs text-muted-foreground">
          <p class="m-0">
            FP8：E4M3 输入、BF16 输出、逐张量缩放系数为 1，关闭快速累加；INT8：INT8 输入、INT32 累加及输出。均测试预先准备数据的原生矩阵乘法，不包含量化、类型转换和反量化。FP8 需要 SM 8.9 或更新 GPU；接口或内核不可用时显示跳过原因。
          </p>
          <p class="m-0">
            使用已安装模型环境，不额外安装依赖。测试会持续占用 GPU，请先停止训练、采样并卸载驻留模型。结果受矩阵规模、功耗、温度及其他程序影响；为非稀疏实测值，不代表完整训练速度或厂商峰值。Tensor Core 内核由 cuBLAS 选择，未通过 profiler 核实。
          </p>
        </div>
      </CardContent>
    </Card>
  </section>
</template>
