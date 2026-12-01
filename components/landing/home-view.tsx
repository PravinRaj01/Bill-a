'use client'

import { useCallback, useEffect, useState } from "react"
import SplashScreen from "@/components/SplashScreen"
import AuthCard from "@/components/landing/auth-card"
import { Landing } from "@/components/landing/landing"

type View = "splash" | "landing" | "auth"

function isInstalledApp() {
  return (
    window.matchMedia("(display-mode: standalone)").matches ||
    (navigator as Navigator & { standalone?: boolean }).standalone === true
  )
}

// What a signed-out visitor sees at /. A browser visit gets the landing page, and "Log in" moves to the
// sign-in card at /?login=1 (a real history entry, so Back returns to the landing). The installed app keeps
// its splash and goes straight to the sign-in card. `startOnAuth` comes from the server: Auth.js sends
// errors and sign-in redirects back to / with ?error= or ?callbackUrl=, and those must land on the card.
export default function HomeView({ startOnAuth }: { startOnAuth: boolean }) {
  const [view, setView] = useState<View>(startOnAuth ? "auth" : "landing")
  const [installed, setInstalled] = useState(false)

  useEffect(() => {
    if (!isInstalledApp()) return
    queueMicrotask(() => {
      setInstalled(true)
      setView("splash")
    })
    const timer = setTimeout(() => setView("auth"), 2500)
    return () => clearTimeout(timer)
  }, [])

  // Back / Forward between the landing and /?login=1.
  useEffect(() => {
    const onPop = () => {
      if (isInstalledApp()) return
      const params = new URLSearchParams(window.location.search)
      setView(params.has("login") || params.has("error") || params.has("callbackUrl") ? "auth" : "landing")
    }
    window.addEventListener("popstate", onPop)
    return () => window.removeEventListener("popstate", onPop)
  }, [])

  const showAuth = useCallback(() => {
    window.history.pushState(null, "", "/?login=1")
    setView("auth")
    window.scrollTo(0, 0)
  }, [])

  const showLanding = useCallback(() => {
    window.history.pushState(null, "", "/")
    setView("landing")
  }, [])

  if (view === "splash") return <SplashScreen />
  if (view === "auth") return <AuthCard onAbout={installed ? undefined : showLanding} />
  return <Landing onLogin={showAuth} />
}
