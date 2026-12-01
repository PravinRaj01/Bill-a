import type { Metadata, Viewport } from "next";
import { Geist_Mono, Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";
import { SwRegister } from "@/components/sw-register";
import { MotionProvider } from "@/components/motion-provider";
import { OrbBackdrop } from "@/components/ui/orb-backdrop";
import { Toaster } from "@/components/ui/sonner";

const jakarta = Plus_Jakarta_Sans({ variable: "--font-jakarta", subsets: ["latin"], display: "swap" });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  metadataBase: new URL("https://bill-a.vercel.app"),
  title: "Bill.a - The Splitter",
  description: "Split a bill exactly, down to the cent, then keep track of who has paid you back. Scan a receipt or type the amount. Free, installable, works offline.",
  openGraph: {
    type: "website",
    url: "/",
    siteName: "Bill.a",
    title: "Bill.a - Split it. Settle it.",
    description: "Split a bill exactly, down to the cent, then keep track of who has paid you back. Scan a receipt or type the amount. Free, installable, works offline.",
    images: [{ url: "/og.jpg", width: 1200, height: 630, alt: "Bill.a: Split it. Settle it. Know exactly who has paid you back." }],
  },
  twitter: {
    card: "summary_large_image",
    title: "Bill.a - Split it. Settle it.",
    description: "Split a bill exactly, down to the cent, then keep track of who has paid you back. Scan a receipt or type the amount. Free, installable, works offline.",
    images: ["/og.jpg"],
  },
  manifest: "/manifest.json",
  appleWebApp: {
    capable: true,
    statusBarStyle: "black-translucent",
    title: "Bill.a",
  },
  icons: {
  icon: [
      { url: '/favicon-white.png', sizes: '64x64', type: 'image/png' },
    ],
  shortcut: '/favicon.ico',
  apple: [
    { url: '/apple-icon.png', sizes: '180x180', type: 'image/png' },
  ],
  },
  formatDetection: {
    telephone: false, // Prevents phone numbers from turning blue/clickable
  },
};

export const viewport: Viewport = {
  themeColor: "#0e0f12",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark" style={{ colorScheme: 'dark' }}>
      <body className={`${jakarta.variable} ${geistMono.variable} antialiased bg-background text-foreground`}>
        <OrbBackdrop />
        <MotionProvider>{children}</MotionProvider>
        <Toaster />
        <SwRegister />
      </body>
    </html>
  );
}