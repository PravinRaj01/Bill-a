import HomeView from "@/components/landing/home-view"

// Signed-in visitors never get here (lib/auth.config.ts redirects / to /dashboard). Auth.js uses / as both
// the sign-in and the error page, so those visits open on the sign-in card instead of the landing page.
export default async function HomePage({ searchParams }: { searchParams: Promise<Record<string, string | string[] | undefined>> }) {
  const params = await searchParams
  const startOnAuth = params.login !== undefined || params.error !== undefined || params.callbackUrl !== undefined
  return <HomeView startOnAuth={startOnAuth} />
}
