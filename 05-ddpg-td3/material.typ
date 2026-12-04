// PDF do material: renderiza o README.md, que é a fonte única do texto.
//   typst compile material.typ
#import "@preview/cmarker:0.1.10"
#import "@preview/mitex:0.2.7": mitex

#set document(title: "DDPG e TD3: Q-learning com ações contínuas")
#set page(paper: "a4", margin: 2cm, numbering: "1")
#set text(lang: "pt", region: "br", size: 10.5pt)
#set par(justify: true)
#show heading.where(level: 1): set text(size: 15pt)
#show raw.where(block: true): set text(size: 8.5pt)
#show raw.where(block: true): block.with(fill: luma(245), inset: 8pt, radius: 3pt, width: 100%)
#show table: set text(size: 8.5pt)
#show image: set image(width: 90%)

#cmarker.render(
  read("README.md"),
  math: mitex,
  scope: (image: (path, alt: none) => image(path, alt: alt)),
)
