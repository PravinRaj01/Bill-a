import HomeView from "@/components/landing/home-view"

// Runs before the page paints. Auth.js uses / as both the sign-in and the error page (?error=, ?callbackUrl=),
// and "Log in" uses ?login=1: those visits open on the sign-in card, so this hides the landing with a style
// tag (removed by components/landing/home-view.tsx when it shows the landing) until the view switches over.
// Reading the URL here instead of with searchParams keeps / a static page.
const AUTH_FIRST = `if(/[?&](login|error|callbackUrl)=/.test(location.search)){var s=document.createElement("style");s.id="auth-first";s.textContent=".landing-root{display:none}";document.head.appendChild(s)}`

// Signed-in visitors never get here (lib/auth.config.ts redirects / to /dashboard).
export default function HomePage() {
  return (
    <>
      <script dangerouslySetInnerHTML={{ __html: AUTH_FIRST }} />
      <HomeView />
    </>
  )
}
