/* Ke Xu - runtime data sources.
   The admin console at portal.hugoxk.online/admin writes the server copy and
   syncs it here automatically, so updating travel or photos never needs a
   manual GitHub commit from the site owner. */

window.HUGOXK_SITE = {
  travelUrl: "data/travel.json",
  portfolioUrl: "data/portfolio.json",
  assetBase: "",
  adminUrl: "https://portal.hugoxk.online/admin"
};

window.HUGOXK_SITE.showDate = function (id, timestamp) {
  const el = document.getElementById(id);
  const date = new Date(timestamp);
  el.hidden = !timestamp || isNaN(date.getTime());
  if (el.hidden) return;
  const zh = document.documentElement.lang === "zh";
  el.textContent = (zh ? "更新于 " : "Updated ") + date.toLocaleDateString(
    zh ? "zh-CN" : "en-GB", { year: "numeric", month: "short", day: "numeric" });
};
