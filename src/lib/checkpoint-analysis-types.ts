/** Shared wire types; safe for browser imports. */
export type CheckpointAction = 'inspect' | 'kernel' | 'taylor' | 'ablate' | 'optimize'
export interface CheckpointTarget {
  group?: 'backbone' | 'neck' | 'head'
  layer?: string
  outputChannel?: number
  inputChannel?: number
}
export interface WeightStats {
  count: number
  mean: number | null
  std: number | null
  rms: number | null
  zeroFraction: number
  nonFinite: number
}
export interface WeightLayer extends WeightStats {
  name: string
  group: string
  shape: number[]
  convolution: boolean
}
export interface CheckpointReport {
  action: CheckpointAction
  sourceSha256: string
  framework: string
  layers?: WeightLayer[]
  groups?: { name: string; parameters: number; tensors: number }[]
  sensitivity?: {
    method: string
    samples: number
    imageIds: number[]
    meanLoss: number
    modules: { name: string; score: number }[]
    layers: {
      name: string
      group: string
      shape: number[]
      score: number | null
      observedSamples: number
      channels: { index: number; score: number }[]
    }[]
  }
  kernel?: {
    layer: string
    shape: number[]
    outputChannel: number
    inputChannel: number
    values: (number | null)[][]
    filters: (WeightStats & { channel: number })[]
  }
  baseline?: number[]
  trials?: { target: CheckpointTarget; factor: number; stats: number[]; deltaMap: number }[]
  candidatePath?: string | null
  bestDeltaMap?: number
  evaluation?: string
  notes: string[]
}
export interface CheckpointTask {
  id: string
  jobId: string
  checkpoint: string
  action: CheckpointAction
  status: 'running' | 'completed' | 'failed' | 'cancelled'
  createdAt: string
  finishedAt?: string
  error?: string
  log?: string
  report?: CheckpointReport
}
