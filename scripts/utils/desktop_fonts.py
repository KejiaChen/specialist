"""Shared font setup for the Specialist desktop interfaces."""

CJK_FAMILIES = (
  "Noto Sans CJK SC",
  "Source Han Sans SC",
  "Source Han Sans CN",
  "WenQuanYi Micro Hei",
  "WenQuanYi Zen Hei",
  "Microsoft YaHei",
  "PingFang SC",
)


def configure_fonts(root):
  from tkinter import font, ttk

  installed = {family.casefold(): family for family in font.families(root)}
  family = next(
    (
      installed[name.casefold()]
      for name in (*CJK_FAMILIES, "song ti", "fangsong ti")
      if name.casefold() in installed
    ),
    None,
  )
  if family:
    for name in font.names(root):
      if name != "TkFixedFont":
        font.nametofont(name, root=root).configure(family=family)
  body = font.nametofont("TkDefaultFont", root=root)
  style = ttk.Style(root)
  style.configure(
    "Treeview", font="TkDefaultFont", rowheight=body.metrics("linespace") + 6
  )
  style.configure("Treeview.Heading", font="TkHeadingFont")
  return family
