"""Lightweight zero-dependency OOXML (.pptx) widescreen 16:9 presentation builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import html
import zipfile


SLIDE_W_EMU = 12192000  # 13.333 in (16:9 widescreen)
SLIDE_H_EMU = 6858000   # 7.5 in
EMU_PER_INCH = 914400


def inches(val: float) -> int:
    return int(round(val * EMU_PER_INCH))


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


@dataclass
class TextRun:
    text: str
    size_pt: float = 14.0
    bold: bool = False
    italic: bool = False
    color: str = "1E293B"
    font: str = "Calibri"


@dataclass
class Paragraph:
    runs: list[TextRun]
    align: str = "l"  # l, ctr, r, just
    bullet: bool = False
    space_after_pt: float = 4.0
    space_before_pt: float = 0.0
    line_spacing: float = 1.15


@dataclass
class ShapeElement:
    x_in: float
    y_in: float
    w_in: float
    h_in: float
    fill_color: str | None = None
    line_color: str | None = None
    line_width_pt: float = 1.0
    shape_type: str = "rect"  # rect, roundRect
    paragraphs: list[Paragraph] = field(default_factory=list)
    margin_lr_in: float = 0.08
    margin_tb_in: float = 0.05


@dataclass
class TableElement:
    x_in: float
    y_in: float
    w_in: float
    h_in: float
    headers: list[str]
    rows: list[list[str]]
    col_widths_in: list[float] | None = None
    header_fill: str = "0F2942"
    header_color: str = "FFFFFF"
    row_alt_fill: str = "F1F5F9"
    font_size_pt: float = 10.5


@dataclass
class ImageElement:
    path: Path
    x_in: float
    y_in: float
    w_in: float
    h_in: float


@dataclass
class SlideData:
    title: str = ""
    bg_color: str = "FFFFFF"
    elements: list[ShapeElement | TableElement | ImageElement] = field(default_factory=list)
    notes: str = ""


class PresentationBuilder:
    """Create a valid 16:9 PowerPoint (.pptx) file with native shapes, tables, and images."""

    def __init__(self) -> None:
        self.slides: list[SlideData] = []

    def add_slide(self, bg_color: str = "FFFFFF", notes: str = "") -> SlideData:
        slide = SlideData(bg_color=bg_color, notes=notes)
        self.slides.append(slide)
        return slide

    def add_rect(
        self,
        slide: SlideData,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
        fill_color: str | None = None,
        line_color: str | None = None,
        line_width_pt: float = 1.0,
        rounded: bool = False,
    ) -> ShapeElement:
        el = ShapeElement(
            x_in=x_in,
            y_in=y_in,
            w_in=w_in,
            h_in=h_in,
            fill_color=fill_color,
            line_color=line_color,
            line_width_pt=line_width_pt,
            shape_type="roundRect" if rounded else "rect",
        )
        slide.elements.append(el)
        return el

    def add_textbox(
        self,
        slide: SlideData,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
        paragraphs: list[Paragraph],
        fill_color: str | None = None,
        line_color: str | None = None,
        rounded: bool = False,
        margin_lr_in: float = 0.08,
        margin_tb_in: float = 0.05,
    ) -> ShapeElement:
        el = ShapeElement(
            x_in=x_in,
            y_in=y_in,
            w_in=w_in,
            h_in=h_in,
            fill_color=fill_color,
            line_color=line_color,
            shape_type="roundRect" if rounded else "rect",
            paragraphs=paragraphs,
            margin_lr_in=margin_lr_in,
            margin_tb_in=margin_tb_in,
        )
        slide.elements.append(el)
        return el

    def add_table(
        self,
        slide: SlideData,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
        headers: list[str],
        rows: list[list[str]],
        col_widths_in: list[float] | None = None,
        font_size_pt: float = 10.5,
        header_fill: str = "0F2942",
    ) -> TableElement:
        tbl = TableElement(
            x_in=x_in,
            y_in=y_in,
            w_in=w_in,
            h_in=h_in,
            headers=headers,
            rows=rows,
            col_widths_in=col_widths_in,
            font_size_pt=font_size_pt,
            header_fill=header_fill,
        )
        slide.elements.append(tbl)
        return tbl

    def add_image(
        self,
        slide: SlideData,
        image_path: str | Path,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
    ) -> ImageElement:
        img = ImageElement(path=Path(image_path), x_in=x_in, y_in=y_in, w_in=w_in, h_in=h_in)
        slide.elements.append(img)
        return img

    def _render_paragraphs_xml(self, paragraphs: list[Paragraph]) -> str:
        if not paragraphs:
            return "<a:p><a:endParaRPr lang=\"en-US\"/></a:p>"
        chunks = []
        for p in paragraphs:
            bu = '<a:buChar char="&#x2022;"/>' if p.bullet else "<a:buNone/>"
            indent = ' marL="228600" indent="-171450"' if p.bullet else ""
            spc_bef = f"<a:spcBef><a:spcPts val=\"{int(p.space_before_pt * 100)}\"/></a:spcBef>" if p.space_before_pt > 0 else ""
            spc_aft = f"<a:spcAft><a:spcPts val=\"{int(p.space_after_pt * 100)}\"/></a:spcAft>" if p.space_after_pt > 0 else ""
            ln_spc = f"<a:lnSpc><a:spcPct val=\"{int(p.line_spacing * 100000)}\"/></a:lnSpc>"
            runs_xml = []
            for r in p.runs:
                b_attr = ' b="1"' if r.bold else ""
                i_attr = ' i="1"' if r.italic else ""
                sz = int(round(r.size_pt * 100))
                runs_xml.append(
                    f'<a:r><a:rPr lang="en-US" sz="{sz}"{b_attr}{i_attr} dirty="0">'
                    f'<a:solidFill><a:srgbClr val="{r.color}"/></a:solidFill>'
                    f'<a:latin typeface="{_esc(r.font)}"/>'
                    f'</a:rPr><a:t>{_esc(r.text)}</a:t></a:r>'
                )
            chunks.append(
                f'<a:p><a:pPr algn="{p.align}"{indent}>{ln_spc}{spc_bef}{spc_aft}{bu}</a:pPr>'
                f'{"".join(runs_xml)}</a:p>'
            )
        return "".join(chunks)

    def _render_shape_xml(self, shape_id: int, el: ShapeElement) -> str:
        x, y, cx, cy = inches(el.x_in), inches(el.y_in), inches(el.w_in), inches(el.h_in)
        fill_xml = (
            f'<a:solidFill><a:srgbClr val="{el.fill_color}"/></a:solidFill>'
            if el.fill_color
            else "<a:noFill/>"
        )
        if el.line_color:
            lw = int(round(el.line_width_pt * 12700))
            line_xml = f'<a:ln w="{lw}"><a:solidFill><a:srgbClr val="{el.line_color}"/></a:solidFill></a:ln>'
        else:
            line_xml = "<a:ln><a:noFill/></a:ln>"

        av_lst = '<a:avLst><a:gd name="adj" fmla="val 4000"/></a:avLst>' if el.shape_type == "roundRect" else "<a:avLst/>"
        l_ins = inches(el.margin_lr_in)
        t_ins = inches(el.margin_tb_in)
        ps_xml = self._render_paragraphs_xml(el.paragraphs)

        return f"""<p:sp>
  <p:nvSpPr>
    <p:cNvPr id="{shape_id}" name="Shape {shape_id}"/>
    <p:cNvSpPr/>
    <p:nvPr/>
  </p:nvSpPr>
  <p:spPr>
    <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
    <a:prstGeom prst="{el.shape_type}">{av_lst}</a:prstGeom>
    {fill_xml}
    {line_xml}
  </p:spPr>
  <p:txBody>
    <a:bodyPr wrap="square" lIns="{l_ins}" tIns="{t_ins}" rIns="{l_ins}" bIns="{t_ins}" anchor="t"/>
    <a:lstStyle/>
    {ps_xml}
  </p:txBody>
</p:sp>"""

    def _render_table_xml(self, shape_id: int, tbl: TableElement) -> str:
        x, y, cx, cy = inches(tbl.x_in), inches(tbl.y_in), inches(tbl.w_in), inches(tbl.h_in)
        n_cols = len(tbl.headers)
        n_rows = 1 + len(tbl.rows)
        if tbl.col_widths_in and len(tbl.col_widths_in) == n_cols:
            col_ws = [inches(w) for w in tbl.col_widths_in]
        else:
            col_ws = [cx // n_cols] * n_cols
        row_h = cy // max(1, n_rows)

        grid_cols = "".join(f'<a:gridCol w="{w}"/>' for w in col_ws)
        sz = int(round(tbl.font_size_pt * 100))

        def _cell_xml(text: str, fill_hex: str, text_hex: str, bold: bool = False, align: str = "l") -> str:
            b_attr = ' b="1"' if bold else ""
            return f"""<a:tc>
  <a:txBody>
    <a:bodyPr/>
    <a:lstStyle/>
    <a:p><a:pPr algn="{align}"/><a:r><a:rPr lang="en-US" sz="{sz}"{b_attr} dirty="0"><a:solidFill><a:srgbClr val="{text_hex}"/></a:solidFill><a:latin typeface="Calibri"/></a:rPr><a:t>{_esc(text)}</a:t></a:r></a:p>
  </a:txBody>
  <a:tcPr marL="73152" marR="73152" marT="45720" marB="45720" anchor="ctr">
    <a:lnL w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnL>
    <a:lnR w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnR>
    <a:lnT w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnT>
    <a:lnB w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnB>
    <a:solidFill><a:srgbClr val="{fill_hex}"/></a:solidFill>
  </a:tcPr>
</a:tc>"""

        rows_xml = []
        hdr_cells = "".join(_cell_xml(h, tbl.header_fill, tbl.header_color, bold=True, align="ctr") for h in tbl.headers)
        rows_xml.append(f'<a:tr h="{row_h}">{hdr_cells}</a:tr>')

        for r_idx, row in enumerate(tbl.rows):
            bg = tbl.row_alt_fill if r_idx % 2 == 1 else "FFFFFF"
            cells = "".join(
                _cell_xml(row[c_idx] if c_idx < len(row) else "", bg, "0F172A", bold=(c_idx == 0), align="l" if c_idx == 0 else "ctr")
                for c_idx in range(n_cols)
            )
            rows_xml.append(f'<a:tr h="{row_h}">{cells}</a:tr>')

        return f"""<p:graphicFrame>
  <p:nvGraphicFramePr>
    <p:cNvPr id="{shape_id}" name="Table {shape_id}"/>
    <p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr>
    <p:nvPr/>
  </p:nvGraphicFramePr>
  <p:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></p:xfrm>
  <a:graphic>
    <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">
      <a:tbl>
        <a:tblPr firstRow="1" bandRow="1"/>
        <a:tblGrid>{grid_cols}</a:tblGrid>
        {"".join(rows_xml)}
      </a:tbl>
    </a:graphicData>
  </a:graphic>
</p:graphicFrame>"""

    def _render_image_xml(self, shape_id: int, r_id: str, el: ImageElement) -> str:
        x, y, cx, cy = inches(el.x_in), inches(el.y_in), inches(el.w_in), inches(el.h_in)
        return f"""<p:pic>
  <p:nvPicPr>
    <p:cNvPr id="{shape_id}" name="Image {shape_id}"/>
    <p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr>
    <p:nvPr/>
  </p:nvPicPr>
  <p:blipFill>
    <a:blip r:embed="{r_id}"/>
    <a:stretch><a:fillRect/></a:stretch>
  </p:blipFill>
  <p:spPr>
    <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
  </p:spPr>
</p:pic>"""

    def save(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        media_entries: list[tuple[str, Path]] = []
        slide_xmls: list[tuple[str, str]] = []
        notes_xmls: list[tuple[int, str]] = []

        media_counter = 1
        for s_idx, slide in enumerate(self.slides, start=1):
            rels = [
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
            ]
            if slide.notes:
                rels.append(
                    f'<Relationship Id="rIdNotes" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{s_idx}.xml"/>'
                )
                notes_xmls.append((s_idx, slide.notes))

            rel_id_num = 2
            shapes_xml = []
            shape_id = 2
            for el in slide.elements:
                if isinstance(el, ShapeElement):
                    shapes_xml.append(self._render_shape_xml(shape_id, el))
                elif isinstance(el, TableElement):
                    shapes_xml.append(self._render_table_xml(shape_id, el))
                elif isinstance(el, ImageElement):
                    ext = el.path.suffix.lower().lstrip(".") or "png"
                    media_name = f"image{media_counter}.{ext}"
                    media_counter += 1
                    media_entries.append((media_name, el.path))
                    r_id = f"rId{rel_id_num}"
                    rel_id_num += 1
                    rels.append(
                        f'<Relationship Id="{r_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{media_name}"/>'
                    )
                    shapes_xml.append(self._render_image_xml(shape_id, r_id, el))
                shape_id += 1

            slide_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="{slide.bg_color}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      {"".join(shapes_xml)}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""
            rel_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  {"".join(rels)}
</Relationships>"""
            slide_xmls.append((slide_xml, rel_xml))

        # Content types
        overrides = [
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
            '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
            '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
        ]
        for idx in range(1, len(self.slides) + 1):
            overrides.append(
                f'<Override PartName="/ppt/slides/slide{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            )
        for idx, _ in notes_xmls:
            overrides.append(
                f'<Override PartName="/ppt/notesSlides/notesSlide{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
            )

        content_types = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Default Extension="jpg" ContentType="image/jpeg"/>
  {"".join(overrides)}
</Types>"""

        root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>"""

        sld_id_lst = "".join(
            f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>'
            for i in range(1, len(self.slides) + 1)
        )
        presentation_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                saveSubsetFonts="1">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst>{sld_id_lst}</p:sldIdLst>
  <p:sldSz cx="{SLIDE_W_EMU}" cy="{SLIDE_H_EMU}"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>"""

        pres_rels_items = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
            f'<Relationship Id="rId{len(self.slides) + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>',
        ]
        for i in range(1, len(self.slides) + 1):
            pres_rels_items.append(
                f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            )
        pres_rels = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  {"".join(pres_rels_items)}
</Relationships>"""

        slide_master = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
               xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
               xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>
    <p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree>
  </p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>"""

        master_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>"""

        slide_layout = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
               xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
               xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">
  <p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sldLayout>"""

        layout_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>"""

        theme_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="QuantumTheme">
  <a:themeElements>
    <a:clrScheme name="QuantumColors">
      <a:dk1><a:srgbClr val="0F172A"/></a:dk1>
      <a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="1E293B"/></a:dk2>
      <a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>
      <a:accent1><a:srgbClr val="0F2942"/></a:accent1>
      <a:accent2><a:srgbClr val="0284C7"/></a:accent2>
      <a:accent3><a:srgbClr val="0D9488"/></a:accent3>
      <a:accent4><a:srgbClr val="D97706"/></a:accent4>
      <a:accent5><a:srgbClr val="7C3AED"/></a:accent5>
      <a:accent6><a:srgbClr val="DC2626"/></a:accent6>
      <a:hlink><a:srgbClr val="0284C7"/></a:hlink>
      <a:folHlink><a:srgbClr val="6366F1"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="QuantumFonts">
      <a:majorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>
      <a:minorFont><a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="QuantumFmt">
      <a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
      <a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
      <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
      <a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
</a:theme>"""

        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("ppt/presentation.xml", presentation_xml)
            zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
            zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master)
            zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", master_rels)
            zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout)
            zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", layout_rels)
            zf.writestr("ppt/theme/theme1.xml", theme_xml)

            for idx, (s_xml, r_xml) in enumerate(slide_xmls, start=1):
                zf.writestr(f"ppt/slides/slide{idx}.xml", s_xml)
                zf.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", r_xml)

            for idx, notes_text in notes_xmls:
                notes_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
         xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
         xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr/>
    <p:sp>
      <p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr/><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>
      <p:spPr/>
      <p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US"/><a:t>{_esc(notes_text)}</a:t></a:r></a:p></p:txBody>
    </p:sp>
  </p:spTree></p:cSld>
</p:notes>"""
                notes_rels = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{idx}.xml"/>
</Relationships>"""
                zf.writestr(f"ppt/notesSlides/notesSlide{idx}.xml", notes_xml)
                zf.writestr(f"ppt/notesSlides/_rels/notesSlide{idx}.xml.rels", notes_rels)

            for media_name, media_path in media_entries:
                zf.write(media_path, f"ppt/media/{media_name}")

        return out
