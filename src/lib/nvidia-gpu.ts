import { exec } from 'child_process';
import { promisify } from 'util';

const execAsync = promisify(exec);

interface GpuInfo {
  id: number;
  name: string;
  utilization: number;
  memoryUsed: number;
  memoryTotal: number;
  temperature: number;
}

export async function getNvidiaGpuInfo(): Promise<GpuInfo[]> {
  try {
    // Try to get GPU info using nvidia-smi
    const { stdout } = await execAsync(
      'nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits',
      { timeout: 5000 }
    );

    const lines = stdout.trim().split('\n');
    const gpus: GpuInfo[] = [];

    for (const line of lines) {
      const parts = line.split(',').map(p => p.trim());
      if (parts.length >= 6) {
        gpus.push({
          id: parseInt(parts[0]) || 0,
          name: parts[1] || 'Unknown GPU',
          utilization: parseFloat(parts[2]) || 0,
          memoryUsed: parseFloat(parts[3]) || 0,
          memoryTotal: parseFloat(parts[4]) || 0,
          temperature: parseFloat(parts[5]) || 0,
        });
      }
    }

    return gpus;
  } catch {
    // nvidia-smi not available or no NVIDIA GPU
    return [];
  }
}
