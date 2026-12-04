import { collectorResponse } from "@/server/api";
import { getSubscriptions } from "@/server/collectors/subscriptions";
import { readGeneralSettings } from "@/server/settings";
import { effectiveSubscriptions } from "@/types/settings";

export const dynamic = "force-dynamic";

export async function GET() {
  // Fail closed: an unreadable/malformed settings file means every provider is off.
  const settings = readGeneralSettings();
  // The experimental subscriptions switches override the agent switches when explicit.
  const enabled = settings.ok
    ? effectiveSubscriptions(settings.data.integrations)
    : { claude: false, codex: false, opencodeGo: false, agy: false };
  return collectorResponse(() => getSubscriptions(enabled));
}
