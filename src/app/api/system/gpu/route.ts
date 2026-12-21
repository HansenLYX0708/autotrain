import { NextResponse } from 'next/server';
import { getNvidiaGpuInfo } from '@/lib/nvidia-gpu';

async function getCpuInfo(): Promise<{ usage: number; memoryUsed: number; memoryTotal: number }> {
  try {
    const os = await import('os');
    const totalMem = os.totalmem();
    const freeMem = os.freemem();
    const usedMem = totalMem - freeMem;

    // Calculate CPU usage (simplified)
    const cpus = os.cpus();
    let totalIdle = 0;
    let totalTick = 0;

    for (const cpu of cpus) {
      for (const type in cpu.times) {
        totalTick += cpu.times[type as keyof typeof cpu.times];
      }
      totalIdle += cpu.times.idle;
    }

    const usage = 100 - ~~(100 * totalIdle / totalTick);

    return {
      usage: Math.min(100, Math.max(0, usage)),
      memoryUsed: Math.round(usedMem / (1024 * 1024)), // MB
      memoryTotal: Math.round(totalMem / (1024 * 1024)), // MB
    };
  } catch {
    return { usage: 0, memoryUsed: 0, memoryTotal: 0 };
  }
}

// GET /api/system/gpu - Get GPU and system information
export async function GET() {
  try {
    const [gpus, cpu] = await Promise.all([
      getNvidiaGpuInfo(),
      getCpuInfo(),
    ]);

    // If no NVIDIA GPU found, show CPU as compute device
    const computeDevices = gpus.length > 0 ? gpus : [{
      id: 0,
      name: 'CPU (No GPU detected)',
      utilization: cpu.usage,
      memoryUsed: cpu.memoryUsed,
      memoryTotal: cpu.memoryTotal,
      temperature: 0,
    }];

    return NextResponse.json({
      success: true,
      data: {
        gpus: computeDevices,
        cpu,
        hasNvidia: gpus.length > 0,
        platform: process.platform,
      },
    });
  } catch (error) {
    console.error('Error getting system info:', error);
    return NextResponse.json(
      {
        success: false,
        error: 'Failed to get system information',
        data: {
          gpus: [{
            id: 0,
            name: 'Unknown Device',
            utilization: 0,
            memoryUsed: 0,
            memoryTotal: 0,
            temperature: 0,
          }],
          cpu: { usage: 0, memoryUsed: 0, memoryTotal: 0 },
          hasNvidia: false,
          platform: process.platform,
        },
      },
      { status: 200 } // Return 200 with default data to not break the UI
    );
  }
}
