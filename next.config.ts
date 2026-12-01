import type { NextConfig } from "next";
import { hostname, networkInterfaces } from "node:os";

const nextConfig: NextConfig = {
  output: "standalone",
  // Next.js 16 also checks dev scripts/HMR when opening the app via an IP.
  // Permit this machine's addresses without allowing arbitrary origins.
  allowedDevOrigins: [
    "localhost",
    "127.0.0.1",
    hostname(),
    ...Object.values(networkInterfaces()).flatMap((entries) =>
      (entries ?? []).filter((entry) => entry.family === "IPv4").map((entry) => entry.address),
    ),
  ],
  /* config options here */
  typescript: {
    ignoreBuildErrors: true,
  },
  reactStrictMode: false,
};

export default nextConfig;
