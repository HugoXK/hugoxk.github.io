// A seeded landscape keeps the same ridgelines and city lights by day and at night.
(() => {
  const scene = document.querySelector('.panorama');
  function paint(night) {
    const canvas = document.createElement('canvas');
    canvas.width = 2880;
    canvas.height = 1680;
    const ctx = canvas.getContext('2d');
    ctx.scale(2, 2);
    let seed = 837;
    const rand = () => (seed = seed * 16807 % 2147483647) / 2147483647;
    function gradient(y, end, colors) {
      const g = ctx.createLinearGradient(0, y, 0, end);
      colors.forEach((c, i) => g.addColorStop(i / (colors.length - 1), c));
      return g;
    }
    function dot(x,y,r,color) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x,y,r,0,Math.PI*2);
      ctx.fill();
    }
    const sun = night ? '#dcf7ff' : '#fff1bc';
    ctx.fillStyle = gradient(0, 570, night ?
      ['#02081d','#092049','#234377','#548eb0'] :
      ['#429bd1','#72c8ed','#ade6fa','#ffe6b3','#ffefcb']);
    ctx.fillRect(0,0,1440,840);
    const halo = ctx.createRadialGradient(1080,408,66,1080,408,420);
    halo.addColorStop(0, night ? '#9aeaff60' : '#ffb052ab');
    halo.addColorStop(1,'#ffffff00');
    dot(1080,408,420,halo);
    for (let i=0;i<620;i++) {
      const x=rand()*1440, y=rand()*455;
      ctx.globalAlpha=rand()*(night ? 1 : 0);
      dot(x,y,rand()*1.25,'white');
    }
    ctx.globalAlpha=1;
    if (night) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(0,0,1440,840);
      ctx.arc(1108,383,85,0,Math.PI*2);
      ctx.clip('evenodd');
      dot(1080,408,96,sun);
      ctx.restore();
    } else {
      dot(1080,408,96,sun);
    }
    for(let i=0;i<95;i++) {
      const x=rand()*1600-100, y=345+rand()*190, w=rand()*155;
      ctx.fillStyle=night?'#84bcfa17':'#ffffff90';
      ctx.fill(new Path2D('M'+x+' '+y+' q'+w+' -8 '+w*2+' -3 Z'));
    }
    function ridge(base, amplitude, color, slope) {
      ctx.fillStyle=color;
      ctx.beginPath();
      ctx.moveTo(0,840);
      let noise=0;
      for (let x=0;x<=1440;x+=2) {
        noise=noise*.92+(rand()-.5)*6;
        const y=base+amplitude*(Math.sin(x/86+base)+.45*Math.sin(x/33)+.21*Math.cos(x/12))+noise+slope*(x-1080);
        ctx.lineTo(x,y);
      }
      ctx.lineTo(1440,840);
      ctx.fill();
    }
    ridge(505,26,night?'#264070':'#8dbace',-.075);
    ridge(536,38,night?'#182e55':'#6495af',.067);
    ridge(574,27,night?'#122745':'#367295',-.08);
    ctx.fillStyle=gradient(594,770,night?['#335787','#081429']:['#9cdedd','#4aa3bf','#081429']);
    ctx.fillRect(0,594,1440,246);
    for(let i=0;i<1600;i++){
      const y=rand()*151, x=1080+(rand()+rand()-1)*(70+y*2.6);
      ctx.fillStyle=night?'#99dcff32':'#ffffff66';
      ctx.fillRect(x,594+y,rand()*22,rand()*1.6);
    }
    ridge(670,32,night?'#192444':'#2f6485',.24);
    ridge(724,42,night?'#101d38':'#214661',-.32);
    for(let i=0;i<1150;i++){
      const x=rand()*1440,y=638+Math.sin(x/79)*17+rand()*rand()*56;
      if(night && (x<850||x>1230))dot(x,y,rand()*1.45,rand()<.5?'#ffba68':'#fff6cd92');
    }
    ridge(784,28,night?'#081429':'#123452',.09);
    // Long vapour trails and an airliner, viewed from below.
    ctx.translate(1060,258);
    ctx.rotate(-.28);
    const trail=ctx.createLinearGradient(-920,0,-52,0);
    trail.addColorStop(0,'#ffffff00');
    trail.addColorStop(1,night?'#c8e7ffaf':'#ffffff');
    ctx.fillStyle=trail;
    ctx.fill(new Path2D('M-920 -24 L-22 -13 L-22 -11 L-920 -9 Z M-920 13 L-22 10 L-22 12 L-920 28 Z'));
    ctx.fillStyle='#101932';
    ctx.fill(new Path2D('M-91 0 L-112 -39 L-99 -39 L-67 -9 L-25 -10 L-58 -52 L-48 -51 L12 -10 L67 -10 Q85 -10 97 -2 Q111 0 111 5 Q102 12 65 12 L16 12 L-55 58 L-67 58 L-29 12 L-67 8 L-100 17 L-108 16 L-87 5 Z'));
    ctx.fillStyle=night?'#b6d7ff':'#ffe0b9';
    ctx.fill(new Path2D('M-71 -9 L67 -10 Q85 -10 97 -2 Q79 -8 68 -7 L-67 -6 Z M-112 -39 L-99 -39 L-67 -9 L-100 -36Z'));
    ctx.fillStyle='#263658';
    ctx.fill(new Path2D('M-63 56 L-25 6 L19 4 Z'));
    ctx.fillStyle='#0b1328';
    ctx.fill(new Path2D('M-23 24 h19 q6 8 0 15 h-19 q-6 -7 0 -15 M-22 -22 h15 v10 h-15 Z'));
    for(let x=-57;x<77;x+=5)dot(x,-2,.95,sun);
    dot(-64,58,2,'#ff683e');
    dot(-53,-51,1.6,'white');
    scene.append(canvas);
  }
  paint(false);
  paint(true);
  const toggle=document.getElementById('night');
  function setNight(active) {
    document.body.classList.toggle('night',active);
    document.documentElement.dataset.theme = active ? 'dark' : 'light';
    document.querySelector('meta[name="theme-color"]').content = active ? '#081429' : '#dff3ff';
    toggle.setAttribute('aria-pressed',active);
    document.dispatchEvent(new Event('themechange'));
    try { localStorage.setItem('life-night',String(active)); } catch {}
  }
  let saved = false;
  try { saved = localStorage.getItem('life-night') === 'true'; } catch {}
  setNight(saved);
  toggle.addEventListener('click',()=>setNight(!document.body.classList.contains('night')));
})();
