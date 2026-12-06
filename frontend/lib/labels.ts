/**
 * Labels for the Ask answer card. The answer text itself is written by the backend in the question's language;
 * these are the fixed words around it (pills, table, headings). Arabic is Modern Standard Arabic and has NOT been
 * reviewed by a native Gulf speaker. The reasoning trace stays English on purpose: it is the engineering audit trail.
 */
export type Lang = "en" | "ar";

export const langOf = (queryLanguage: string): Lang => (queryLanguage === "en" ? "en" : "ar");

const INTENT_AR: Record<string, string> = {
  event_planning: "تخطيط موسمي", reorder: "إعادة طلب", search: "بحث", analysis: "تحليل", trend: "اتجاهات",
};

const FLAG_AR: Record<string, string> = {
  stock_snapshot_stale: "رقم المخزون قديم.",
  stock_projected_without_replenishment: "المخزون مقدّر على افتراض عدم وصول أي توريدات.",
  open_orders_unknown: "طلبات الشراء المفتوحة غير معروفة ومفترضة صفرًا.",
  high_masked_share: "نفد مخزون المنتج في أيام كثيرة من سجله، لذا تعلّم التنبؤ من بيانات أقل.",
  beyond_validated_horizon: "الفترة أبعد مما شمله الاختبار الرجعي.",
  lead_time_assumed: "مدة توريد المورّد مفترضة وليست مسجّلة.",
  non_event_window: "لا توجد مناسبة في هذه الفترة، والاختبار الرجعي شمل فترات المناسبات فقط.",
};

export function flagTextAr(flag: string): string | null {
  if (flag.startsWith("events_without_history:")) return "تتداخل مع مناسبة بلا سجل مبيعات سابق للتعلم منه.";
  return FLAG_AR[flag] ?? null;
}

export const LABELS = {
  en: {
    confidence: (p: string) => `${p} confidence`,
    intent: (i: string) => i.replace(/_/g, " "),
    insufficient: "insufficient data",
    quantities: "Order quantities (from the forecasting engine)",
    sku: "SKU", quantity: "Quantity", window: "Window", orderBy: "Order by", coverage: "Coverage",
    indicative: "indicative", notValidated: "not validated",
    trace: "Reasoning trace", traceNote: "",
  },
  ar: {
    confidence: (p: string) => `الثقة ${p}`,
    intent: (i: string) => INTENT_AR[i] ?? i.replace(/_/g, " "),
    insufficient: "بيانات غير كافية",
    quantities: "كميات الطلب (من محرك التنبؤ)",
    sku: "المنتج", quantity: "الكمية", window: "الفترة", orderBy: "آخر موعد للطلب", coverage: "التغطية",
    indicative: "تقديرية", notValidated: "غير مُختبرة",
    trace: "مسار الاستدلال", traceNote: "(بالإنجليزية)",
  },
} as const;
