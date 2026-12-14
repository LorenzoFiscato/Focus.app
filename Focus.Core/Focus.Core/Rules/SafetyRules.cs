using Focus.Core.Models;

namespace Focus.Core.Rules;

public static class SafetyRules
{
    public static bool MustPass(NotificationInfo notification)
    {
        ArgumentNullException.ThrowIfNull(notification);

        return notification.IsCall
               || notification.IsAlarm
               || notification.IsSecurityCode;
    }

    public static NotificationDecision? Evaluate(NotificationInfo notification)
    {
        ArgumentNullException.ThrowIfNull(notification);

        if (!MustPass(notification))
            return null;

        return new NotificationDecision(
            Action: NotificationAction.Passa,
            Probability: null,
            Reason: NotificationReason.Regola,
            Explanation: "Notifica protetta da una regola di sicurezza.");
    }
}