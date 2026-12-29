/* Distribución estimada de mobiliario sobre la planta. Unidades en metros. */
(() => {
  const TYPES = [
    [/cama|bed/i, 1.5, 1.95, true],
    [/sof|sillón/i, 1.8, .85, true],
    [/armario|gabinete|librero|estante/i, 1.1, .48, true],
    [/escritorio|mesa/i, 1.15, .65, true],
    [/silla|chair/i, .55, .55, false],
  ];
  const dimensions = label => {
    const row = TYPES.find(t => t[0].test(label || ''));
    return row ? { width: row[1], depth: row[2], wall: row[3] } : null;
  };
  const dot = (a,b) => a.x*b.x+a.z*b.z;
  const sub = (a,b) => ({x:a.x-b.x,z:a.z-b.z});
  function axes(angle) {
    return [{x:Math.cos(angle),z:-Math.sin(angle)}, {x:Math.sin(angle),z:Math.cos(angle)}];
  }
  function footprint(o, pad=0) {
    const [u,v]=axes(o.rotation || 0), a=o.width/2+pad, b=o.depth/2+pad;
    return [-1,1].flatMap(i => [-1,1].map(j => ({
      x:o.x+i*a*u.x+j*b*v.x, z:o.z+i*a*u.z+j*b*v.z
    })));
  }
  function inside(p, polygon) {
    let hit=false;
    for(let i=0,j=polygon.length-1;i<polygon.length;j=i++) {
      const a=polygon[i],b=polygon[j];
      if ((a.z>p.z)!==(b.z>p.z) && p.x<(b.x-a.x)*(p.z-a.z)/(b.z-a.z)+a.x) hit=!hit;
    }
    return hit;
  }
  function overlaps(a,b,pad=.05) {
    const ac=footprint(a,pad),bc=footprint(b,pad);
    for(const axis of [...axes(a.rotation||0),...axes(b.rotation||0)]) {
      const av=ac.map(p=>dot(p,axis)),bv=bc.map(p=>dot(p,axis));
      if(Math.max(...av)<Math.min(...bv) || Math.max(...bv)<Math.min(...av)) return false;
    }
    return true;
  }
  function snapRectangle(points) {
    if(points.length!==4) return points;
    let cx=0,cz=0,c=0,s=0;
    for(let i=0;i<4;i++) {
      const a=points[i],b=points[(i+1)%4],angle=Math.atan2(b.z-a.z,b.x-a.x);
      const len=Math.hypot(b.x-a.x,b.z-a.z);
      cx+=a.x/4; cz+=a.z/4;
      c+=len*Math.cos(4*angle); s+=len*Math.sin(4*angle);
    }
    if(Math.hypot(c,s)<.01) return points;
    const angle=Math.atan2(s,c)/4, co=Math.cos(angle), si=Math.sin(angle);
    const local=points.map(p=>({x:(p.x-cx)*co+(p.z-cz)*si,z:-(p.x-cx)*si+(p.z-cz)*co}));
    const keys=local.map(p=>(p.x>=0?1:0)+','+(p.z>=0?1:0));
    if(new Set(keys).size!==4) return points;
    const mean=(axis,positive)=>local.filter(p=>(p[axis]>=0)===positive).reduce((v,p)=>v+p[axis],0)/2;
    const xx=[mean('x',false),mean('x',true)],zz=[mean('z',false),mean('z',true)];
    const result=points.map((p,i)=>{
      const x=xx[local[i].x>=0?1:0],z=zz[local[i].z>=0?1:0];
      return {...p,x:cx+x*co-z*si,z:cz+x*si+z*co};
    });
    // Evitar cambios grandes cuando la planta no parece rectangular.
    const shift=result.reduce((v,p,i)=>v+Math.hypot(p.x-points[i].x,p.z-points[i].z),0)/4;
    const span=Math.min(xx[1]-xx[0],zz[1]-zz[0]);
    return span>.8 && shift<span*.22 ? result : points;
  }
  function arrange(items, polygon, walls) {
    if(polygon.length<3) return {items:[],omitted:items.length};
    const center={x:polygon.reduce((s,p)=>s+p.x,0)/polygon.length,
      z:polygon.reduce((s,p)=>s+p.z,0)/polygon.length};
    const edges=walls.filter(w=>w.length>.25).map(w=>{
      const dx=(w.b.x-w.a.x)/w.length,dz=(w.b.z-w.a.z)/w.length;
      let n={x:-dz,z:dx};
      const mid={x:(w.a.x+w.b.x)/2,z:(w.a.z+w.b.z)/2};
      if(dot(n,sub(center,mid))<0) n={x:-n.x,z:-n.z};
      // El eje local +Z apunta hacia el interior de la habitación.
      return {...w,dx,dz,n,rotation:Math.atan2(n.x,n.z)};
    });
    const blocked=[];
    for(const w of edges) for(const op of w.openings || []) {
      if(op.type!=='door') continue;
      const t=(op.sStart+op.sEnd)/2;
      blocked.push({x:w.a.x+w.dx*w.length*t+w.n.x*.42,z:w.a.z+w.dz*w.length*t+w.n.z*.42,
        width:Math.max(.4,op.width),depth:.84,rotation:w.rotation});
    }
    const ranked=items.map((o,i)=>({...o, spec:dimensions(o.label), order:i}))
      .filter(o=>o.spec).sort((a,b)=>(b.confidence||.5)-(a.confidence||.5) ||
        Number(b.spec.wall)-Number(a.spec.wall) || a.order-b.order);
    const placed=[];
    let omitted=items.length-ranked.length;
    for(const item of ranked) {
      const spec=item.spec;
      // La anchura observada solo modifica moderadamente la plantilla.
      const width=Math.max(spec.width*.8,Math.min(spec.width*1.25,item.width||spec.width));
      const depth=spec.depth;
      const candidates=[];
      const add=(x,z,rotation,wallDistance=0)=>candidates.push({x,z,rotation,width,depth,wallDistance});
      for(const w of edges) {
        const t0=Math.max(0,Math.min(w.length,dot(sub(item,w.a),{x:w.dx,z:w.dz})));
        for(const shift of [0,-.35,.35,-.7,.7,-1.2,1.2,-2,2]) {
          const t=Math.max(width/2+.09,Math.min(w.length-width/2-.09,t0+shift));
          if(w.length<width+.18) continue;
          for(const inset of [.09,.35,.8,1.3]) {
            add(w.a.x+w.dx*t+w.n.x*(depth/2+inset),
                w.a.z+w.dz*t+w.n.z*(depth/2+inset),w.rotation,inset);
          }
        }
      }
      for(const angle of edges.map(w=>w.rotation)) {
        for(const dx of [0,-.4,.4,-.8,.8,-1.4,1.4]) for(const dz of [0,-.4,.4,-.8,.8,-1.4,1.4])
          add(item.x+dx,item.z+dz,angle,spec.wall?1.4:0);
      }
      let best=null,score=Infinity;
      for(const c of candidates) {
        if(!footprint(c,.04).every(p=>inside(p,polygon))) continue;
        if([...placed,...blocked].some(p=>overlaps(c,p))) continue;
        const displacement=Math.hypot(c.x-item.x,c.z-item.z);
        const cost=displacement + (spec.wall ? .65*c.wallDistance : .08*c.wallDistance);
        if(cost<score) {score=cost; best=c;}
      }
      if(!best || score>3.2) {omitted++; continue;}
      placed.push({...item,...best, spec:undefined, order:undefined, wallDistance:undefined});
    }
    return {items:placed,omitted};
  }
  window.RoomConstraints={arrange,dimensions,footprint,overlaps,inside,snapRectangle};
})();
