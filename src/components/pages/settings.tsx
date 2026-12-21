'use client'

import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { EngineeringAccessCard } from '@/components/engineering-access-card'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Badge } from '@/components/ui/badge'
import { 
  Settings as SettingsIcon, 
  Save, 
  RefreshCw,
  FolderOpen,
  Terminal,
  CheckCircle2,
  AlertCircle,
  Loader2,
  Cpu,
  Shield,
  Plus,
  Trash2,
  X
} from 'lucide-react'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { FRAMEWORK_LIST, FRAMEWORK_META } from '@/lib/frameworks'
import { useAuth } from '@/contexts/auth-context'
import { toast } from '@/hooks/use-toast'

interface GpuPythonMapping {
  gpuId: number
  pythonPath: string
}

/**
 * A per-framework interpreter override.
 *
 * Needed because a PaddlePaddle environment has no `torch` and a torch
 * environment has no `paddle`, so the per-GPU mapping below cannot serve both
 * runtimes. `framework` is a framework name, or `"<framework>:<gpuId>"` when a
 * specific GPU needs its own build.
 */
interface FrameworkPythonMapping {
  framework: string
  pythonPath: string
}

interface SystemConfig {
  condaEnv: string
  condaPath: string
  pythonEnvsBasePath: string
  gpuPythonMappings: GpuPythonMapping[]
  userConfigsPath: string
  userDatabasePath: string
  paddleDetectionPath: string
  paddleClasPath: string
  paddleSegPath: string
  torchPath: string
  frameworkPythonMappings: FrameworkPythonMapping[]
  defaultFramework: string
}

export function SettingsPage() {
  const { user, isAuthenticated, isLoading: authLoading } = useAuth()
  const router = useRouter()
  const [config, setConfig] = useState<SystemConfig>({
    condaEnv: '',
    condaPath: '',
    pythonEnvsBasePath: '',
    gpuPythonMappings: [],
    userConfigsPath: '',
    userDatabasePath: '',
    paddleDetectionPath: '',
    paddleClasPath: '',
    paddleSegPath: '',
    torchPath: '',
    frameworkPythonMappings: [],
    defaultFramework: 'PaddleDetection',
  })
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [saveStatus, setSaveStatus] = useState<'idle' | 'success' | 'error'>('idle')
  const [availableGpus, setAvailableGpus] = useState<number[]>([0, 1, 2, 3])

  // Check if user is admin
  useEffect(() => {
    if (!authLoading && isAuthenticated && user?.role !== 'admin') {
      toast({
        title: 'Access Denied',
        description: 'Only administrators can access the settings page.',
        variant: 'destructive',
      })
      router.push('/')
    }
  }, [authLoading, isAuthenticated, user, router, toast])

  // Fetch GPU info to show available GPUs
  useEffect(() => {
    const fetchGpuInfo = async () => {
      try {
        const response = await fetch('/api/system/gpu')
        if (response.ok) {
          const result = await response.json()
          const gpus = result.data?.gpus || []
          if (Array.isArray(gpus) && gpus.length > 0) {
            setAvailableGpus(gpus.map((g: {id: number}) => g.id).sort((a: number, b: number) => a - b))
          }
        }
      } catch (error) {
        console.error('Failed to fetch GPU info:', error)
      }
    }
    fetchGpuInfo()
  }, [])

  useEffect(() => {
    const fetchConfig = async () => {
      try {
        const response = await fetch('/api/settings')
        if (response.ok) {
          const result = await response.json()
          const data = result.data || result
          if (data) {
            // Parse gpuPythonMappings from JSON string
            let mappings: GpuPythonMapping[] = []
            if (data.gpuPythonMappings) {
              try {
                const parsed = JSON.parse(data.gpuPythonMappings)
                mappings = Object.entries(parsed).map(([gpuId, path]) => ({
                  gpuId: parseInt(gpuId, 10),
                  pythonPath: path as string
                })).sort((a, b) => a.gpuId - b.gpuId)
              } catch {
                mappings = []
              }
            }

            // Parse frameworkPythonMappings. Keys are framework names (optionally
            // "<framework>:<gpuId>"), values are interpreter paths.
            let frameworkMappings: FrameworkPythonMapping[] = []
            if (data.frameworkPythonMappings) {
              try {
                const parsed = JSON.parse(data.frameworkPythonMappings)
                frameworkMappings = Object.entries(parsed).map(([framework, path]) => ({
                  framework,
                  pythonPath: path as string,
                }))
              } catch {
                frameworkMappings = []
              }
            }
            
            setConfig({
              condaEnv: data.condaEnv || '',
              condaPath: data.condaPath || '',
              pythonEnvsBasePath: data.pythonEnvsBasePath || '',
              gpuPythonMappings: mappings,
              userConfigsPath: data.userConfigsPath || '',
              userDatabasePath: data.userDatabasePath || '',
              paddleDetectionPath: data.paddleDetectionPath || '',
              paddleClasPath: data.paddleClasPath || '',
              paddleSegPath: data.paddleSegPath || '',
              torchPath: data.torchPath || '',
              frameworkPythonMappings: frameworkMappings,
              defaultFramework: data.defaultFramework || 'PaddleDetection',
            })
          }
        } else if (response.status === 403) {
          toast({
            title: 'Access Denied',
            description: 'Only administrators can access settings.',
            variant: 'destructive',
          })
          router.push('/')
        }
      } catch (error) {
        console.error('Failed to fetch config:', error)
      } finally {
        setLoading(false)
      }
    }

    if (user?.role === 'admin') {
      fetchConfig()
    }
  }, [user, router, toast])

  const handleSave = async () => {
    setSaving(true)
    setSaveStatus('idle')
    
    try {
      // Convert gpuPythonMappings to JSON string
      const mappingsObject: Record<string, string> = {}
      config.gpuPythonMappings.forEach(mapping => {
        if (mapping.pythonPath.trim()) {
          mappingsObject[mapping.gpuId.toString()] = mapping.pythonPath.trim()
        }
      })

      const frameworkMappingsObject: Record<string, string> = {}
      config.frameworkPythonMappings.forEach(mapping => {
        if (mapping.framework.trim() && mapping.pythonPath.trim()) {
          frameworkMappingsObject[mapping.framework.trim()] = mapping.pythonPath.trim()
        }
      })
      
      const payload = {
        condaEnv: config.condaEnv,
        condaPath: config.condaPath,
        pythonEnvsBasePath: config.pythonEnvsBasePath,
        gpuPythonMappings: JSON.stringify(mappingsObject),
        userConfigsPath: config.userConfigsPath,
        userDatabasePath: config.userDatabasePath,
        paddleDetectionPath: config.paddleDetectionPath,
        paddleClasPath: config.paddleClasPath,
        paddleSegPath: config.paddleSegPath,
        torchPath: config.torchPath,
        frameworkPythonMappings: JSON.stringify(frameworkMappingsObject),
        defaultFramework: config.defaultFramework,
      }
      
      const response = await fetch('/api/settings', {
        method: 'PUT',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
      })
      
      if (response.ok) {
        setSaveStatus('success')
        setTimeout(() => setSaveStatus('idle'), 3000)
      } else if (response.status === 403) {
        toast({
          title: 'Access Denied',
          description: 'Only administrators can modify settings.',
          variant: 'destructive',
        })
        setSaveStatus('error')
      } else {
        setSaveStatus('error')
      }
    } catch (error) {
      console.error('Failed to save config:', error)
      setSaveStatus('error')
    } finally {
      setSaving(false)
    }
  }

  const addGpuMapping = () => {
    // Find next available GPU ID
    const usedGpuIds = config.gpuPythonMappings.map(m => m.gpuId)
    const nextGpuId = availableGpus.find(id => !usedGpuIds.includes(id))
    
    if (nextGpuId === undefined) {
      toast({
        title: 'No available GPU',
        description: 'All detected GPUs already have mappings configured.',
        variant: 'destructive',
      })
      return
    }
    
    setConfig(prev => ({
      ...prev,
      gpuPythonMappings: [...prev.gpuPythonMappings, { gpuId: nextGpuId, pythonPath: '' }]
        .sort((a, b) => a.gpuId - b.gpuId)
    }))
  }

  const removeGpuMapping = (gpuId: number) => {
    setConfig(prev => ({
      ...prev,
      gpuPythonMappings: prev.gpuPythonMappings.filter(m => m.gpuId !== gpuId)
    }))
  }

  const updateGpuMapping = (gpuId: number, pythonPath: string) => {
    setConfig(prev => ({
      ...prev,
      gpuPythonMappings: prev.gpuPythonMappings.map(m => 
        m.gpuId === gpuId ? { ...m, pythonPath } : m
      )
    }))
  }

  // Show loading while checking auth
  if (authLoading || loading) {
    return (
      <div className="flex items-center justify-center h-[400px]">
        <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
      </div>
    )
  }

  // Show access denied for non-admin users
  if (user?.role !== 'admin') {
    return (
      <div className="flex flex-col items-center justify-center h-[400px] space-y-4">
        <Shield className="w-16 h-16 text-muted-foreground" />
        <div className="text-center">
          <h2 className="text-xl font-semibold">Access Denied</h2>
          <p className="text-muted-foreground">
            Only administrators can access the settings page.
          </p>
        </div>
        <Button onClick={() => router.push('/')}>Go to Dashboard</Button>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Settings</h1>
          <p className="text-muted-foreground">
            Configure your training environment (Admin Only)
          </p>
        </div>
        <Button onClick={handleSave} disabled={saving}>
          {saving ? (
            <Loader2 className="w-4 h-4 mr-2 animate-spin" />
          ) : (
            <Save className="w-4 h-4 mr-2" />
          )}
          Save Changes
        </Button>
      </div>

      {/* Save Status */}
      {saveStatus === 'success' && (
        <div className="flex items-center gap-2 text-sm text-emerald-600 bg-emerald-500/10 border border-emerald-500/20 rounded-lg p-3">
          <CheckCircle2 className="w-4 h-4" />
          Settings saved successfully
        </div>
      )}
      {saveStatus === 'error' && (
        <div className="flex items-center gap-2 text-sm text-destructive bg-destructive/10 border border-destructive/20 rounded-lg p-3">
          <AlertCircle className="w-4 h-4" />
          Failed to save settings
        </div>
      )}

      <EngineeringAccessCard />

      {/* Environment Configuration */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Terminal className="w-5 h-5" />
            Environment Configuration
          </CardTitle>
          <CardDescription>
            Configure Python environment and GPU settings
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          {/* Conda Configuration */}
          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-2">
              <Label htmlFor="condaEnv">Conda Environment Name</Label>
              <Input
                id="condaEnv"
                value={config.condaEnv}
                onChange={(e) => setConfig({ ...config, condaEnv: e.target.value })}
                placeholder="paddle or paddle_env"
              />
              <p className="text-xs text-muted-foreground">
                Name of the conda environment with PaddlePaddle installed (optional)
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="condaPath">Conda Executable Path</Label>
              <div className="flex gap-2">
                <Input
                  id="condaPath"
                  value={config.condaPath}
                  onChange={(e) => setConfig({ ...config, condaPath: e.target.value })}
                  placeholder="C:\\Users\\name\\anaconda3\\Scripts\\conda.exe"
                />
                <Button variant="outline" size="icon">
                  <FolderOpen className="w-4 h-4" />
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">
                Full path to conda.exe (Windows) or conda (Linux/Mac)
              </p>
            </div>
          </div>

          {/* Python Environments Base Path */}
          <div className="border-t pt-4">
            <div className="flex items-center gap-2 mb-4">
              <Badge variant="secondary">GPU Python Environments</Badge>
            </div>
            
            <div className="space-y-4">
              <div className="space-y-2">
                <Label htmlFor="pythonEnvsBasePath">Python Environments Base Path</Label>
                <div className="flex gap-2">
                  <Input
                    id="pythonEnvsBasePath"
                    value={config.pythonEnvsBasePath}
                    onChange={(e) => setConfig({ ...config, pythonEnvsBasePath: e.target.value })}
                    placeholder="C:\\envs or /opt/envs"
                  />
                  <Button variant="outline" size="icon">
                    <FolderOpen className="w-4 h-4" />
                  </Button>
                </div>
                <p className="text-xs text-muted-foreground">
                  Base directory where multiple Python environments are stored. Each GPU can have its own Python environment.
                </p>
              </div>

              {/* GPU Python Mappings */}
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <Label className="text-sm">GPU-Specific Python Paths</Label>
                  <Button type="button" variant="outline" size="sm" onClick={addGpuMapping}>
                    <Plus className="w-4 h-4 mr-1" />
                    Add GPU Mapping
                  </Button>
                </div>
                
                {config.gpuPythonMappings.length === 0 ? (
                  <p className="text-sm text-muted-foreground italic">
                    No GPU-specific Python mappings configured. Click "Add GPU Mapping" to configure Python paths for specific GPUs.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {config.gpuPythonMappings.map((mapping) => (
                      <div key={mapping.gpuId} className="flex items-center gap-2 p-2 rounded-lg border bg-muted/30">
                        <div className="flex items-center gap-2 min-w-[80px]">
                          <Cpu className="w-4 h-4 text-muted-foreground" />
                          <span className="font-medium text-sm">GPU {mapping.gpuId}</span>
                        </div>
                        <Input
                          value={mapping.pythonPath}
                          onChange={(e) => updateGpuMapping(mapping.gpuId, e.target.value)}
                          placeholder={`${config.pythonEnvsBasePath || 'C:\\envs'}\\gpu${mapping.gpuId}\\python.exe`}
                          className="flex-1"
                        />
                        <Button 
                          variant="ghost" 
                          size="icon" 
                          onClick={() => removeGpuMapping(mapping.gpuId)}
                          className="text-destructive hover:text-destructive"
                        >
                          <Trash2 className="w-4 h-4" />
                        </Button>
                      </div>
                    ))}
                  </div>
                )}
                
                <p className="text-xs text-muted-foreground">
                  Configure Python executable paths for each GPU. When training starts, the system will use the Python path corresponding to the selected GPU(s).
                </p>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Framework Paths */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <FolderOpen className="w-5 h-5" />
            Framework Paths
          </CardTitle>
          <CardDescription>
            Configure paths to the PaddlePaddle repositories and the bundled PyTorch trainer
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <div className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="paddleDetectionPath">PaddleDetection Path</Label>
              <div className="flex gap-2">
                <Input
                  id="paddleDetectionPath"
                  value={config.paddleDetectionPath}
                  onChange={(e) => setConfig({ ...config, paddleDetectionPath: e.target.value })}
                  placeholder="C:\\workspace\\PaddleDetection"
                />
                <Button variant="outline" size="icon">
                  <FolderOpen className="w-4 h-4" />
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">
                Path to PaddleDetection repository
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="paddleClasPath">PaddleClas Path</Label>
              <div className="flex gap-2">
                <Input
                  id="paddleClasPath"
                  value={config.paddleClasPath}
                  onChange={(e) => setConfig({ ...config, paddleClasPath: e.target.value })}
                  placeholder="C:\\workspace\\PaddleClas"
                />
                <Button variant="outline" size="icon">
                  <FolderOpen className="w-4 h-4" />
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">
                Path to PaddleClas repository
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="paddleSegPath">PaddleSeg Path</Label>
              <div className="flex gap-2">
                <Input
                  id="paddleSegPath"
                  value={config.paddleSegPath}
                  onChange={(e) => setConfig({ ...config, paddleSegPath: e.target.value })}
                  placeholder="C:\\workspace\\PaddleSeg"
                />
                <Button variant="outline" size="icon">
                  <FolderOpen className="w-4 h-4" />
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">
                Path to PaddleSeg repository
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="torchPath">PyTorch Trainer Path (torchtrain)</Label>
              <div className="flex gap-2">
                <Input
                  id="torchPath"
                  value={config.torchPath}
                  onChange={(e) => setConfig({ ...config, torchPath: e.target.value })}
                  placeholder="D:\\_work\\projects\\autoTraining\\Autotrain_g\\torchtrain"
                />
                <Button variant="outline" size="icon">
                  <FolderOpen className="w-4 h-4" />
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">
                Shared by the <strong>TorchDet</strong> and <strong>TorchSeg</strong> frameworks.
                This trainer ships with the app, so the default points at the{' '}
                <code>torchtrain/</code> folder next to the server — you normally do not need to
                change it.
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Framework Python environments */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Cpu className="w-5 h-5" />
            Framework Python Environments
          </CardTitle>
          <CardDescription>
            Per-framework interpreter overrides. Required for the PyTorch frameworks, because a
            PaddlePaddle environment has no <code>torch</code> and the GPU mapping above normally
            points at PaddlePaddle environments.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {config.frameworkPythonMappings.length === 0 && (
            <p className="text-sm text-muted-foreground">
              No overrides configured. Jobs fall back to the per-GPU Python mapping.
            </p>
          )}

          {config.frameworkPythonMappings.map((mapping, index) => (
            <div key={index} className="flex gap-2 items-end">
              <div className="space-y-2 w-56">
                <Label>Framework</Label>
                <Select
                  value={mapping.framework}
                  onValueChange={(value) => {
                    const next = [...config.frameworkPythonMappings]
                    next[index] = { ...next[index], framework: value }
                    setConfig({ ...config, frameworkPythonMappings: next })
                  }}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="Select framework" />
                  </SelectTrigger>
                  <SelectContent>
                    {FRAMEWORK_LIST.map((f) => (
                      <SelectItem key={f} value={f}>{f}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2 flex-1">
                <Label>Python Executable</Label>
                <Input
                  value={mapping.pythonPath}
                  onChange={(e) => {
                    const next = [...config.frameworkPythonMappings]
                    next[index] = { ...next[index], pythonPath: e.target.value }
                    setConfig({ ...config, frameworkPythonMappings: next })
                  }}
                  placeholder="D:\\pythonEnvs\\torchEnv\\Scripts\\python.exe"
                />
              </div>
              <Button
                variant="outline"
                size="icon"
                onClick={() => setConfig({
                  ...config,
                  frameworkPythonMappings: config.frameworkPythonMappings.filter((_, i) => i !== index),
                })}
              >
                <Trash2 className="w-4 h-4" />
              </Button>
            </div>
          ))}

          <Button
            variant="outline"
            onClick={() => {
              // Default to the first framework that has no mapping yet, so
              // clicking Add twice does not create a duplicate key.
              const used = new Set(config.frameworkPythonMappings.map((m) => m.framework))
              const next = FRAMEWORK_LIST.find((f) => !used.has(f)) ?? FRAMEWORK_LIST[0]
              setConfig({
                ...config,
                frameworkPythonMappings: [
                  ...config.frameworkPythonMappings,
                  { framework: next, pythonPath: '' },
                ],
              })
            }}
          >
            <Plus className="w-4 h-4 mr-2" />
            Add Framework Environment
          </Button>
        </CardContent>
      </Card>

      {/* User Storage Paths */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <FolderOpen className="w-5 h-5" />
            User Storage Paths
          </CardTitle>
          <CardDescription>
            Configure base paths for user-specific configs and database storage
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <div className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="userConfigsPath">User Configs Base Path</Label>
              <div className="flex gap-2">
                <Input
                  id="userConfigsPath"
                  value={config.userConfigsPath}
                  onChange={(e) => setConfig({ ...config, userConfigsPath: e.target.value })}
                  placeholder="C:\\configs or /opt/configs"
                />
                <Button variant="outline" size="icon">
                  <FolderOpen className="w-4 h-4" />
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">
                Base directory for user-specific training configurations. Each user will have a subfolder containing training config files (replaces PaddleDetection\configs\autotrain).
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="userDatabasePath">User Database Base Path</Label>
              <div className="flex gap-2">
                <Input
                  id="userDatabasePath"
                  value={config.userDatabasePath}
                  onChange={(e) => setConfig({ ...config, userDatabasePath: e.target.value })}
                  placeholder="C:\\user_data or /opt/user_data"
                />
                <Button variant="outline" size="icon">
                  <FolderOpen className="w-4 h-4" />
                </Button>
              </div>
              <p className="text-xs text-muted-foreground">
                Base directory for storing user database and related data files.
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Default Framework */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <SettingsIcon className="w-5 h-5" />
            Default Settings
          </CardTitle>
          <CardDescription>
            Configure default framework and preferences
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="space-y-4">
            <div className="space-y-2">
              <Label>Default Framework</Label>
              <div className="flex flex-wrap gap-3">
                {FRAMEWORK_LIST.map((f) => (
                  <Button
                    key={f}
                    variant={config.defaultFramework === f ? 'default' : 'outline'}
                    onClick={() => setConfig({ ...config, defaultFramework: f })}
                  >
                    {f}
                  </Button>
                ))}
              </div>
              <p className="text-xs text-muted-foreground">
                Framework to use by default for new projects
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* System Status */}
      <Card>
        <CardHeader>
          <CardTitle>System Status</CardTitle>
          <CardDescription>
            Current system health and availability
          </CardDescription>
        </CardHeader>
        <CardContent>
          {/* Reflects whether each framework's repository path is set. The
              Dashboard's Environment Check verifies the contents; this card is
              only a configuration summary, so it must not claim "Ready" for a
              framework the admin never pointed anywhere. */}
          <div className="grid gap-4 md:grid-cols-3">
            {FRAMEWORK_LIST.map((f) => {
              const configured = !!config[FRAMEWORK_META[f].pathField as keyof SystemConfig]
              return (
                <div key={f} className="flex items-center gap-3 p-3 rounded-lg border bg-muted/50">
                  <div className={`w-2 h-2 rounded-full ${configured ? 'bg-emerald-500' : 'bg-muted-foreground/40'}`} />
                  <div>
                    <div className="font-medium text-sm">{f}</div>
                    <div className="text-xs text-muted-foreground">
                      {configured ? 'Path configured' : 'Path not set'}
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
