/*
 * إعدادات الواجهة — عدّل هذا الملف فقط لربط الواجهة بالنموذج.
 *
 * apiUrl : عنوان الخدمة الخلفية (POST). اتركه فارغًا لتعمل الواجهة بوضع العرض التجريبي.
 * stream : true إذا كانت الخدمة تُرسل النص تدريجيًا (text/plain متدفق)، وfalse إذا كانت تُرجع JSON كاملًا.
 * headers: ترويسات إضافية (مثل Authorization).
 *
 * الطلب  (JSON):  { "mode": "tashkeel" | "hadith", "text": "نص المستخدم" }
 * الرد   (JSON):  { "answer": "النص المُشكَّل" }
 */
window.QAYYIM_CONFIG = {
  apiUrl: '/api/chat',
  stream: false,
  headers: {},
  timeoutMs: 60000
};
