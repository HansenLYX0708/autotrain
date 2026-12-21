import { NextRequest, NextResponse } from 'next/server'
import { requireAdmin } from '@/lib/auth'
import { engineeringAccess } from '@/lib/engineering-access'
import { projectsDir } from '@/lib/annotation-store'
import { db } from '@/lib/db'
import { resolveDatasetRoot } from '@/lib/dataset-paths'
import { reviewProgress, verifySplit } from '@/lib/engineering-link'

export async function POST(request: NextRequest) {
  const auth = await requireAdmin(request)
  if (auth instanceof NextResponse) return auth
  const access = await engineeringAccess('review')
  if (access instanceof NextResponse) return access
  const { set, datasetId, projectId } = await request.json()
  if (!/^[a-f0-9]{64}$/.test(set) || typeof projectId !== 'string') return NextResponse.json({error:'Invalid request'},{status:400})
  try {
    const progress = await reviewProgress(projectsDir(auth.userId),set)
    if (!datasetId) return NextResponse.json(progress)
    const dataset = await db.dataset.findFirst({where:{id:datasetId,projectId},include:{user:{select:{username:true}}}})
    const config = await db.systemConfig.findFirst()
    const root = dataset && resolveDatasetRoot(dataset.datasetDir,config?.userDatabasePath,dataset.user?.username)
    if (!root || !dataset?.trainAnnoPath || !dataset.trainImagePath || !dataset.evalAnnoPath || !dataset.evalImagePath ||
        progress.reviewed!==progress.hashes.length) throw new Error('Not ready')
    const train = await verifySplit(root,dataset.trainAnnoPath,dataset.trainImagePath,progress.hashes)
    const validation = await verifySplit(root,dataset.evalAnnoPath,dataset.evalImagePath,progress.hashes)
    if (train.matched!==progress.hashes.length || validation.matched) throw new Error('Invalid split')
    return NextResponse.json({...progress,datasetId,train:train.digest,validation:validation.digest})
  } catch {
    return NextResponse.json({error:'Check annotation project, reviewed images, COCO training membership and validation leakage.'},{status:409})
  }
}
