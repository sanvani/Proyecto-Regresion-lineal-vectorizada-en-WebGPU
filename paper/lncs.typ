// Minimal Springer LNCS-style template for Typst (no external packages, so it compiles offline).
// Mimics llncs.cls: 155 x 235 mm page, 122 x 193 mm text block, Times-like 10 pt body.
// This is NOT an official Springer template; it reproduces the visual conventions only.

#let short-title(t) = if t.len() > 70 { t.slice(0, 67) + "..." } else { t }

#let lncs(
  title: "",
  authors: (),
  institute: none,
  email: none,
  abstract: none,
  keywords: (),
  lang: "es",
  body,
) = {
  let serif = ("Liberation Serif", "Times New Roman", "Libertinus Serif")
  set document(title: title, author: authors.map(a => a.name))
  set page(
    width: 155mm,
    height: 235mm,
    margin: (x: 16.5mm, top: 21mm, bottom: 21mm),
    header: context {
      let n = counter(page).get().first()
      if n > 1 {
        set text(size: 9pt)
        if calc.odd(n) {
          align(right)[#text(style: "italic", [#short-title(title)]) #h(1em) #n]
        } else {
          align(left)[#n #h(1em) #text(style: "italic", [#authors.map(a => a.short).join(", ")])]
        }
      }
    },
  )
  set text(font: serif, size: 10pt, lang: lang)
  set par(justify: true, leading: 0.62em, first-line-indent: 1em, spacing: 0.62em)
  set heading(numbering: "1.1")
  show heading: it => {
    set text(font: serif)
    if it.level == 1 {
      set text(size: 12pt, weight: "bold")
      v(1.6em, weak: true)
      block(sticky: true)[#if it.numbering != none [#counter(heading).display() #h(0.6em)]#it.body]
      v(0.9em, weak: true)
    } else if it.level == 2 {
      set text(size: 10pt, weight: "bold")
      v(1.3em, weak: true)
      block(sticky: true)[#counter(heading).display() #h(0.6em) #it.body]
      v(0.7em, weak: true)
    } else {
      set text(size: 10pt, weight: "bold", style: "italic")
      v(1em, weak: true)
      block(sticky: true)[#it.body]
      v(0.5em, weak: true)
    }
  }
  set math.equation(numbering: "(1)")
  set figure(gap: 0.9em)
  show figure.caption: it => {
    set text(size: 9pt)
    set par(justify: true, first-line-indent: 0pt)
    strong[#it.supplement #it.counter.display(it.numbering).] + [ ] + it.body
  }
  show figure.where(kind: table): set figure.caption(position: top)
  show figure: set block(breakable: false, above: 1em, below: 1em)
  set table(stroke: none, inset: (x: 5pt, y: 3pt))
  show table: it => {
    set text(size: 9pt)
    it
  }
  set raw(syntaxes: ())
  show raw: set text(size: 8pt, font: ("DejaVu Sans Mono", "Liberation Mono"))
  show link: set text(font: ("DejaVu Sans Mono", "Liberation Mono"), size: 8.5pt)
  set list(indent: 1em, body-indent: 0.6em)
  set enum(indent: 1em, body-indent: 0.6em)

  // --- title block ---
  align(center)[
    #v(1.2em)
    #text(size: 14pt, weight: "bold")[#title]
    #v(1.6em)
    #set par(first-line-indent: 0pt)
    #text(size: 10pt)[
      #authors.enumerate().map(((i, a)) => [#a.name#super[#(i + 1)] #if "orcid" in a [#a.orcid]]).join([, ])
    ]
    #v(1em)
    #set text(size: 9pt)
    #if institute != none [
      #super[1] #institute \
      #if email != none [#text(font: ("DejaVu Sans Mono", "Liberation Mono"), size: 8.5pt)[#email]]
    ]
  ]
  v(1.2em)
  if abstract != none {
    block(width: 100%, inset: (x: 0.9em))[
      #set text(size: 9pt)
      #set par(first-line-indent: 0pt, leading: 0.55em)
      #strong[#if lang == "es" [Resumen.] else [Abstract.]] #abstract
      #v(0.5em)
      #strong[#if lang == "es" [Palabras clave:] else [Keywords:]] #keywords.join([ · ])
    ]
  }
  v(0.6em)
  body
}

