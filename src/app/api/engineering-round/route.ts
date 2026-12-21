import path from 'node:path'
import { createHash } from 'node:crypto'
import { NextRequest, NextResponse } from 'next/server'
import { parseDocument } from 'yaml'
import { requireAdmin } from '@/lib/auth'
import { engineeringAccess } from '@/lib/engineering-access'
import { db } from '@/lib/db'
import { resolveDatasetRoot } from '@/lib/dataset-paths'
import { extractPaddleDetEffectiveParams } from '@/lib/det-analysis'
import { fileHash } from '@/lib/engineering-link'
import { validationSummary } from '@/lib/engineering-validation'
import { getWorkDir } from '@/lib/frameworks'
import { bestWeightsPath } from '@/lib/job-commands'

export async function HEAD(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  const access = await engineeringAccess('training')
  return access instanceof NextResponse ? access : new NextResponse(null, { status: 204 })
}

// Resolve only the current administrator's server-created job; no client-provided config/weight paths.
export async function POST(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  const access = await engineeringAccess('training')
  if (access instanceof NextResponse) return access
  const { projectId, model, dataset, config, name, gpu, framework='TorchDet' } = await request.json()
  const fail = (error: string) => NextResponse.json({ error },{status:409})
  if (!['TorchDet','PaddleDetection'].includes(framework) || typeof name!=='string' || typeof gpu!=='string' ||
      typeof projectId!=='string' || !/^cycle_[a-f0-9]{32}_([1-9]|10)$/.test(name) || !/^(0|[1-9]\d?)$/.test(gpu) ||
      [model,dataset,config].some(x=>typeof x?.id!=='string')) return fail('Invalid experiment')
  const [project,m,d,c,settings,owner,jobs] = await Promise.all([
    db.project.findFirst({where:{id:projectId,framework}}),
    db.model.findFirst({where:{id:model.id,projectId}}),
    db.dataset.findFirst({where:{id:dataset.id,projectId},include:{user:{select:{username:true}}}}),
    db.trainingConfig.findFirst({where:{id:config.id,projectId}}),
    db.systemConfig.findFirst(),db.user.findUnique({where:{id:auth.userId}}),
    db.trainingJob.findMany({where:{userId:auth.userId,name}}),
  ])
  if (!project || !m || !d || !c || !owner || !settings?.userConfigsPath || !settings.userDatabasePath ||
      m.updatedAt.toISOString()!==model.updatedAt || d.updatedAt.toISOString()!==dataset.updatedAt ||
      c.updatedAt.toISOString()!==config.updatedAt || !c.yamlConfig || !m.yamlConfig || !d.yamlConfig) {
    return fail('Missing storage or changed project/configuration. Refresh the catalog.')
  }
  const paddle=framework==='PaddleDetection'
  const kind=paddle?'analysis':'eval'
  if (!jobs.length) return NextResponse.json({state:'new'})
  const job=jobs[0]
  if (jobs.length!==1 || job.projectId!==projectId || job.modelId!==m.id || job.datasetId!==d.id ||
      job.configId!==c.id || JSON.parse(job.trainingParams||'{}').gpuIds!==gpu || !job.outputDir ||
      !job.yamlConfig || !job.configPath) return fail('Conflicting job identity')
  const configPath=path.join(settings.userConfigsPath,owner.username,'jobs',name+'.yml')
  if (path.resolve(settings.userConfigsPath,job.configPath)!==path.resolve(configPath) ||
      path.resolve(job.outputDir)!==path.resolve(settings.userDatabasePath,owner.username,'jobs',name) ||
      await fileHash(configPath)!==createHash('sha256').update(job.yamlConfig).digest('hex')) return fail('Job files changed')
  const work = getWorkDir(project.framework,settings)
  const root = resolveDatasetRoot(d.datasetDir,settings.userDatabasePath,d.user?.username)
  const yaml = parseDocument(job.yamlConfig)
  if (!work || !root || yaml.errors.length) return fail('Cannot resolve training dataset')
  if (paddle) {
    const effective=extractPaddleDetEffectiveParams(job.yamlConfig)
    if (effective.metric?.toUpperCase()!=='COCO' || !effective.nms?.tunable ||
        !effective.evalDataset?.datasetDir || yaml.get('uniform_output_enabled')===true ||
        path.resolve(work,String(yaml.get('save_dir')||''))!==path.resolve(job.outputDir))
      return fail('Paddle cycles require COCO, MultiClassNMS and flat model_final.pdparams output')
  }
  for (const [key,anno,images] of [['TrainDataset',d.trainAnnoPath,d.trainImagePath],['EvalDataset',d.evalAnnoPath,d.evalImagePath]]) {
    if (!key || !anno || !images) return fail('Missing registered splits')
    const base = path.resolve(work,String(yaml.getIn([key,'dataset_dir'])||''))
    if (path.resolve(base,String(yaml.getIn([key,'anno_path'])||''))!==path.resolve(root,anno) ||
        path.resolve(base,String(yaml.getIn([key,'image_dir'])||''))!==path.resolve(root,images)) {
      return fail('Merged YAML overrides the registered dataset')
    }
  }
  if (job.status!=='completed') return NextResponse.json({state:job.status,id:job.id})
  const weightsPath=bestWeightsPath(project.framework,job.outputDir)
  const evals=await db.validationJob.findMany({where:{trainingJobId:job.id,name:name+'_eval',userId:auth.userId}})
  if (!evals.length) {
    await fileHash(weightsPath)
    return NextResponse.json({state:'evaluate',id:job.id,kind,configPath,weightsPath})
  }
  const v=evals[0]
  if (evals.length!==1 || v.type!==kind || v.configPath!==configPath || v.weightsPath!==weightsPath ||
      v.projectId!==projectId) return fail('Evaluation mismatch')
  if (v.status==='running'||v.status==='pending') return NextResponse.json({state:'evaluating'})
  const {id,updatedAt,type,trainingJobId,status,resultJson}=v
  const result=validationSummary({id,name:v.name,updatedAt,type,projectId,trainingJobId,status,resultJson})
  if (v.status!=='completed'||!result.datasetSha256||!result.protocol||result.map===null||
      !result.modelSha256||result.modelSha256!==await fileHash(weightsPath)) return fail('Incomplete independent evaluation')
  return NextResponse.json({state:'complete',id:job.id,validation:v.id,model:result.modelSha256,
    job:{id:job.id,name,projectId,updatedAt:job.updatedAt,datasetId:d.id,modelId:m.id,configId:c.id,
      status:job.status,currentEpoch:job.currentEpoch,totalEpochs:job.totalEpochs,unit:'epoch',
      yamlSha256:createHash('sha256').update(job.yamlConfig).digest('hex'),indexStatus:'empty',files:[]},
    evaluation:{...result,frames:[],errors:null,errorsTruncated:true}})
}
