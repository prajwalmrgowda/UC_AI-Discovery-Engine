"""Urban Company AI Discovery Engine — Streamlit app.

Run locally:  streamlit run app.py
"""
import json

import pandas as pd
import streamlit as st

import collect
import engine

st.set_page_config(page_title="UC discovery engine", page_icon=":material/travel_explore:", layout="wide")
st.title("Urban Company AI Discovery Engine")
st.markdown("##### Why do some customers book another service within 90 days, and others don't?")
st.caption("Analyses public reviews and comments with AI · Independent student project, not affiliated with Urban Company")

DATA_FILES = (engine.REVIEWS_PATH, engine.ANALYSIS_PATH, engine.CORRECTIONS_PATH)


@st.cache_data(ttl=600)
def load(version=None):
    reviews = engine.load_reviews()
    analysis = engine.load_analysis()
    df_ai = engine.joined(reviews, analysis)  # pure AI labels (for golden-set accuracy)
    df = engine.joined(reviews, analysis, engine.load_corrections())  # with reviewer corrections
    return reviews, df, df_ai


def data_version():
    """Changes whenever the data files change, so the cache refreshes automatically."""
    return tuple(f.stat().st_mtime if f.exists() else 0 for f in DATA_FILES)


reviews, df, df_ai = load(data_version())
pct = st.column_config.NumberColumn(format="percent")
link = st.column_config.LinkColumn("source link", display_text="open")
CATEGORY_OPTIONS = engine.CATEGORIES
THEME_OPTIONS = list(engine.THEMES)


def quote_line(q):
    meta = ", ".join(str(x) for x in (q.get("source"), q.get("category")) if x)
    if pd.notna(q.get("rating")):
        meta += f", {int(q['rating'])}★"
    return f"> {q['quote']}  \n> — {meta}"


with st.container(horizontal=True, vertical_alignment="center"):
    last = reviews.fetched_at.max() if "fetched_at" in reviews and len(reviews) else "never"
    st.caption(f"Data last fetched: **{last}** · {len(reviews):,} reviews collected · {len(df):,} analysed. "
               "Refreshes automatically every day.")
    if st.button("Fetch latest", icon=":material/refresh:", key="refresh"):
        with st.status("Fetching new reviews…", expanded=True) as status:
            new = collect.update(log=st.write)
            status.update(label="Analysing new reviews…")
            try:
                analysed = engine.run_all(limit=60, log=st.write)
            except RuntimeError as e:
                st.write(str(e))
                analysed = 0
            status.update(label=f"Added {new} new reviews, analysed {analysed}.", state="complete")
        load.clear()
        st.rerun()

VIEW_HEADINGS = {
    "Summary": ("Summary", "Why customers return or don't, their workarounds and unmet needs, the main opportunity and target segment"),
    "Findings": ("Detailed findings", "Every theme quantified and compared across sources, categories, ratings and customer groups"),
    "Evidence": ("Evidence & corrections", "The customer quotes behind every number, and manual correction of AI labels"),
    "Validation": ("Validation", "Golden-set labelling, AI accuracy, and the log of corrected AI output"),
    "Bias & limitations": ("Bias & limitations", "Method, how the two biases are handled, and what this data cannot show"),
    "Export": ("Export", "Download every result as CSV, JSON or one zip"),
    "Try it": ("Try it", "Paste any review and see how the engine analyses it"),
    "Add reviews": ("Add reviews", "Add Reddit, Trustpilot or forum excerpts collected by hand"),
}
view = st.segmented_control("View", list(VIEW_HEADINGS), default="Summary", key="view",
                            label_visibility="collapsed")
if view:
    heading, description = VIEW_HEADINGS[view]
    st.header(heading, divider="gray")
    st.caption(description)

if df.empty and view not in ("Try it", "Add reviews"):
    st.info("No analysed reviews yet. Run `python engine.py` with an LLM_API_KEY set.")
    st.stop()

rel = df[df.relevant]

# ----------------------------------------------------------------------------------------
if view == "Summary":
    ranking = engine.opportunity_ranking(df)
    top = ranking.iloc[0]
    top_barrier = ranking[ranking.kind == "barrier to remove"].iloc[0]
    segments = engine.segment_profile(df, top.theme)
    seg = segments.iloc[0] if len(segments) else None
    drivers, barriers = engine.drivers_and_barriers(df)

    st.subheader("What the engine concludes")
    with st.container(horizontal=True):
        st.metric("Main opportunity area", top.theme, border=True,
                  help=f"{top.description}. Highest opportunity score: common, far more frequent in non-return-signal reviews, "
                       "and addressable from the customer side.")
        st.metric("Non-return vs return signals mentioning it",
                  f"{top.share_non_return_signal:.0%} vs {top.share_return_signal:.0%}", border=True)
        if seg is not None:
            st.metric("Candidate target segment", seg.category, border=True,
                      help=f"{seg.theme_share:.0%} of {seg.category} reviews mention {top.theme}; "
                           f"{seg.non_return_signal_share:.0%} carry a non-return signal.")
        st.metric("Relevant reviews analysed", f"{len(rel):,}", border=True)
    st.caption("Hypotheses from public reviews, to be validated in user interviews. See **Bias & limitations**.")

    st.subheader("Where the data comes from")
    names = {"play_store": "Play Store", "app_store": "App Store", "youtube": "YouTube"}
    per_source = rel.assign(src=rel.source.map(lambda s: names.get(s, "Hand-collected (Trustpilot, forums, Reddit)")))
    analysed = df.assign(src=df.source.map(lambda s: names.get(s, "Hand-collected (Trustpilot, forums, Reddit)")))
    m_all = engine.mentions(df).assign(src=lambda x: x.source.map(lambda s: names.get(s, "Hand-collected (Trustpilot, forums, Reddit)")))
    with st.container(horizontal=True):
        for src, n in per_source.src.value_counts().items():
            top_themes = m_all[m_all.src == src].theme.value_counts().head(2).index.tolist()
            st.metric(src, f"{n:,} relevant", border=True,
                      delta=f"of {int((analysed.src == src).sum()):,} analysed", delta_color="off", delta_arrow="off",
                      help="Most mentioned: " + ", ".join(top_themes) if top_themes else None)
    st.caption("Filter quotes by source in **Evidence & corrections**; compare themes by source in **Findings**.")

    # Repeat drivers vs non-return barriers --------------------------------------------
    st.subheader("Why customers return, and why they don't")
    left, right = st.columns(2, gap="large")
    for col, frame, title, group, kind in (
            (left, drivers, "Repeat booking drivers", "return signal", "enabler"),
            (right, barriers, "Non-return barriers", "non-return signal", "barrier")):
        with col, st.container(border=True):
            st.markdown(f"**{title}** (more common in {group} reviews)")
            for r in frame.itertuples():
                st.markdown(f"**{r.theme}**: {r.share_return_signal:.0%} of return-signal vs {r.share_non_return_signal:.0%} "
                            f"of non-return-signal reviews ({abs(r.gap) * 100:.0f} pts higher in {group} reviews)  \n"
                            f":gray[{r.description}]")
                for q in engine.top_quotes(df, r.theme, group, kind, n=2).to_dict("records"):
                    st.markdown(quote_line(q))

    compare = ranking.set_index("theme")[["share_non_return_signal", "share_return_signal"]].rename(
        columns={"share_non_return_signal": "non-return signal", "share_return_signal": "return signal"})
    compare = compare.loc[(compare["non-return signal"] - compare["return signal"]).sort_values().index]
    st.bar_chart(compare * 100, horizontal=True, stack=False, x_label="% of reviews in group", y_label="",
                 alt="Theme share in return vs non-return signal reviews")

    # Workarounds ------------------------------------------------------------------------
    st.subheader("Workarounds: what customers do instead")
    alts = engine.alternatives_by_group(df)
    left, right = st.columns([1, 2], gap="large")
    with left:
        if alts.empty:
            st.write("No workarounds mentioned.")
        else:
            st.dataframe(alts, alt="Workarounds mentioned, by group")
            st.caption("Reviews mentioning each alternative, by group.")
    with right:
        for q in engine.workaround_quotes(df, n=5).to_dict("records"):
            st.markdown(quote_line(q) + f" · *{q['workaround']}*")

    # Unmet needs ---------------------------------------------------------------------------
    st.subheader("Unmet needs that emerge consistently")
    needs = engine.load_needs()
    if needs:
        st.caption(f"AI clustered {needs['sample_size']} complaint and workaround quotes (sampled across the top "
                   f"barrier themes) into needs. Each count is the number of verified quotes behind the need. "
                   f"Generated {needs['generated']}.")
        table = pd.DataFrame(needs["needs"])
        st.dataframe(table[["need", "supporting_quotes", "share_of_sample", "explanation", "workaround"]],
                     hide_index=True, alt="Unmet needs",
                     column_config={"share_of_sample": pct,
                                    "supporting_quotes": st.column_config.ProgressColumn(
                                        "supporting quotes", min_value=0, max_value=int(table.supporting_quotes.max()),
                                        format="%d")})
        with st.expander("Example quotes for each need"):
            for n in needs["needs"]:
                st.markdown(f"**{n['need']}**")
                for q in n["examples"]:
                    st.markdown(f"> {q}")
    else:
        st.info("Unmet needs not generated yet.")
    if st.button("Generate unmet needs from current data", icon=":material/auto_awesome:", key="needs"):
        try:
            with st.spinner("Clustering complaints into unmet needs…"):
                engine.synthesize_needs(engine.make_client(), df)
            st.rerun()
        except Exception as e:
            st.error(f"Could not generate unmet needs ({type(e).__name__}). Try again in a minute.")

    # Opportunities -----------------------------------------------------------------------
    st.subheader("Opportunity areas, quantified and compared")
    st.dataframe(
        ranking[["theme", "kind", "score", "share_balanced", "share_non_return_signal", "share_return_signal", "gap",
                 "customer_side_lever", "reviews"]],
        hide_index=True, alt="Opportunity ranking",
        column_config={"score": st.column_config.ProgressColumn("score", min_value=0, max_value=100, format="%d"),
                       "share_balanced": pct, "share_non_return_signal": pct, "share_return_signal": pct, "gap": pct})
    st.caption("Score = reach (star-balanced share) × separation (difference between non-return and return signal "
               "shares) × addressability (1 customer-side fix allowed, 0.5 partly, 0.25 limited, 0 excluded such as "
               "pricing). Barriers are more common in non-return-signal reviews; drivers in return-signal reviews. "
               "Both kinds are on one scale; the strongest = 100.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader(f"Target segment: where {top.theme} hits hardest")
        st.dataframe(segments, hide_index=True, alt="Segments for the top theme",
                     column_config={"theme_share": pct, "non_return_signal_share": pct, "return_signal_share": pct})
        st.caption(f"Categories with at least {engine.MIN_SEGMENT} reviews.")
    with right:
        st.subheader(f"The major barrier ({top_barrier.theme}), in customers' words")
        for q in engine.top_quotes(df, top_barrier.theme).to_dict("records")[:4]:
            st.markdown(quote_line(q))

    st.subheader("AI-written brief")
    if engine.SUMMARY_PATH.exists():
        st.markdown(engine.SUMMARY_PATH.read_text(encoding="utf-8"))
    else:
        st.info("No brief generated yet.")
    if st.button("Generate brief from current data", icon=":material/auto_awesome:", key="synth"):
        try:
            with st.spinner("Writing brief…"):
                engine.synthesize(engine.make_client(), df)
            st.rerun()
        except Exception as e:
            st.error(f"Could not generate the brief ({type(e).__name__}). Try again in a minute.")

# ----------------------------------------------------------------------------------------
elif view == "Findings":
    with st.container(horizontal=True):
        st.metric("Reviews analysed", f"{len(df):,}", border=True)
        st.metric("Relevant", f"{len(rel):,}", border=True)
        st.metric("Sources", rel.source.nunique(), border=True)
        st.metric("Return signals", int((rel.group == "return signal").sum()), border=True)
        st.metric("Non-return signals", int((rel.group == "non-return signal").sum()), border=True)

    st.subheader("Coverage by source")
    coverage = (reviews.assign(analysed=reviews.id.isin(set(df.id)))
                .groupby("source").agg(collected=("id", "size"), analysed=("analysed", "sum")))
    coverage["relevant"] = rel.groupby("source").size().reindex(coverage.index).fillna(0).astype(int)
    st.dataframe(coverage.sort_values("collected", ascending=False), alt="Collected and analysed items per source")
    if (coverage.analysed < coverage.collected).any():
        st.caption("Some sources are still waiting for analysis; they appear in the findings once analysed.")

    st.subheader("Themes, quantified")
    table = engine.theme_table(df)
    st.dataframe(table, hide_index=True, alt="Theme comparison",
                 column_config={"share_balanced": pct, "share_non_return_signal": pct, "share_return_signal": pct,
                                "share_raw": pct})
    st.caption(
        "**share_balanced**: share of reviews mentioning the theme, with every star rating (1–5★) weighted "
        "equally so the pile of 1★ and 5★ reviews doesn't dominate. **share_raw**: unweighted share. "
        "**non-return vs return signals**: themes far more common among people who say they stopped or won't return "
        "point to what separates the two groups. **customer_side_lever**: whether the brief's constraints allow a "
        "customer-side fix.")

    st.subheader("How themes differ by segment")
    by = st.segmented_control("Compare by", ["category", "rating_band", "source", "group"], default="category", key="by")
    if by:
        segment_table = engine.breakdown(df, by)
        st.dataframe(segment_table, alt=f"Theme share by {by}", column_config={c: pct for c in segment_table.columns})
        st.caption("Cells are the share of reviews in that segment mentioning the theme. Segments with n < 20 are anecdotal.")

    st.subheader("What triggers a need")
    triggers = pd.DataFrame([t for t in rel.need_trigger if t], columns=["summary", "quote"])
    if triggers.empty:
        st.write("None mentioned.")
    else:
        st.dataframe(triggers, hide_index=True, alt="Need triggers")

# ----------------------------------------------------------------------------------------
elif view == "Evidence":
    m = engine.mentions(df)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        theme = st.selectbox("Theme", THEME_OPTIONS, key="ev_theme")
        kind = st.segmented_control("Type", ["barrier", "enabler"], selection_mode="multi",
                                    default=["barrier", "enabler"], key="ev_type")
        group = st.segmented_control("Group", ["return signal", "non-return signal", "no signal"], selection_mode="multi",
                                     default=["return signal", "non-return signal", "no signal"], key="ev_group")
        sources = st.multiselect("Source", sorted(m.source.unique()), key="ev_source", placeholder="All sources")
    st.caption(engine.THEMES[theme][0])
    sel = m[(m.theme == theme) & m.type.isin(kind or []) & m.group.isin(group or [])
            & (m.source.isin(sources) if sources else True)].reset_index(drop=True)
    st.write(f"{sel.id.nunique()} reviews · **select a row** to check or correct the AI's labels")
    picked = st.dataframe(
        sel[["quote", "type", "rating", "category", "group", "source", "text", "url"]],
        hide_index=True, alt="Supporting quotes", key="ev_table", on_select="rerun", selection_mode="single-row",
        column_config={"url": link, "text": st.column_config.TextColumn("full review", width="large")})

    rows = picked.selection.rows
    if rows:
        review_id = sel.iloc[rows[0]].id
        row = df[df.id == review_id].iloc[0]
        ai_row = df_ai[df_ai.id == review_id].iloc[0]
        current = engine.labels_of(row)
        st.subheader("Correct the AI's classification")
        with st.container(border=True):
            st.markdown(f"**Review** ({row.source}{', ' + str(int(row.rating)) + '★' if pd.notna(row.rating) else ''}): "
                        f"{row.text}")
            st.caption(f"AI labels: {json.dumps(engine.labels_of(ai_row))}"
                       + ("  ·  **already corrected**" if row.corrected else ""))
            with st.form(f"correct_{review_id}"):
                with st.container(horizontal=True):
                    relevant = st.toggle("Relevant", value=current["relevant"])
                    category = st.selectbox("Category", CATEGORY_OPTIONS, index=CATEGORY_OPTIONS.index(current["category"]))
                    repeat = st.selectbox("Repeat signal", engine.REPEAT_SIGNALS,
                                          index=engine.REPEAT_SIGNALS.index(current["repeat_signal"]))
                barrier_themes = st.multiselect("Barrier themes", THEME_OPTIONS, default=current["barrier_themes"])
                enabler_themes = st.multiselect("Enabler themes", THEME_OPTIONS, default=current["enabler_themes"])
                note = st.text_input("Why the AI was wrong (for the AI Evidence Log)")
                if st.form_submit_button("Save correction", type="primary"):
                    fields = {"relevant": relevant, "category": category, "repeat_signal": repeat,
                              "barrier_themes": barrier_themes, "enabler_themes": enabler_themes}
                    engine.save_correction(review_id, fields, engine.labels_of(ai_row), note)
                    load.clear()
                    st.success("Correction saved. All counts now use your labels for this review.")
                    st.rerun()

# ----------------------------------------------------------------------------------------
elif view == "Validation":
    st.subheader("1. Label the golden set by hand (blind)")
    st.write("Label these 20 reviews yourself **without** looking at the AI's labels, then save. "
             "The engine's accuracy is measured against your labels below.")
    to_label = pd.read_csv("data/golden_to_label.csv", dtype={"id": str})
    if engine.GOLDEN_PATH.exists():
        saved = pd.read_csv(engine.GOLDEN_PATH, dtype={"id": str}).set_index("id")
        for col in ("category", "repeat_signal", "themes", "notes"):
            if col in saved:
                to_label[col] = to_label.id.map(saved[col])
    to_label["themes"] = to_label.themes.map(
        lambda t: [x.strip() for x in str(t).split(";") if x.strip()] if pd.notna(t) else [])
    for col in ("category", "repeat_signal", "notes"):  # empty columns load as numbers; force text
        to_label[col] = to_label[col].astype("string")
    edited = st.data_editor(
        to_label[["id", "source", "rating", "text", "category", "repeat_signal", "themes", "notes"]],
        hide_index=True, key="golden_editor", disabled=["id", "source", "rating", "text"],
        column_config={
            "text": st.column_config.TextColumn("review", width="large"),
            "category": st.column_config.SelectboxColumn(options=CATEGORY_OPTIONS),
            "repeat_signal": st.column_config.SelectboxColumn(options=engine.REPEAT_SIGNALS),
            "themes": st.column_config.MultiselectColumn(options=THEME_OPTIONS, width="large"),
        })
    with st.container(horizontal=True):
        if st.button("Save my labels", type="primary", key="golden_save"):
            out = edited.copy()
            out["themes"] = out.themes.map(lambda ts: "; ".join(ts or []))
            out.to_csv(engine.GOLDEN_PATH, index=False)
            st.success(f"Saved {int(out.repeat_signal.notna().sum())} labelled reviews.")
            st.rerun()
        if engine.GOLDEN_PATH.exists():
            st.download_button("Download my labels", engine.GOLDEN_PATH.read_bytes(), "golden.csv", "text/csv")
        upload = st.file_uploader("Restore labels from a CSV", type="csv", key="golden_upload",
                                  label_visibility="collapsed")
        if upload is not None and st.button("Load uploaded labels", key="golden_load"):
            engine.GOLDEN_PATH.write_bytes(upload.getvalue())
            st.rerun()

    st.subheader("2. Engine vs. your labels")
    if not engine.GOLDEN_PATH.exists():
        st.info("Save some labels above to see the agreement.")
    else:
        summary, detail = engine.evaluate_golden(df_ai, pd.read_csv(engine.GOLDEN_PATH, dtype={"id": str}))
        if not summary:
            st.info("No labelled rows yet (a row counts once it has a repeat signal).")
        else:
            with st.container(horizontal=True):
                st.metric("Items labelled", summary["items"], border=True)
                st.metric("Theme precision", f"{summary['theme_precision']:.0%}" if summary["theme_precision"] is not None else "–", border=True)
                st.metric("Theme recall", f"{summary['theme_recall']:.0%}" if summary["theme_recall"] is not None else "–", border=True)
                st.metric("Repeat-signal agreement", f"{summary['repeat_signal_agreement']:.0%}", border=True)
                st.metric("Category agreement", f"{summary['category_agreement']:.0%}", border=True)
            only_misses = st.toggle("Show only disagreements (where the AI failed)", value=True)
            shown = detail[~(detail.themes_match & detail.repeat_match & detail.category_match)] if only_misses else detail
            st.dataframe(shown, hide_index=True, alt="Golden set comparison")
            st.caption("Measured against the AI's original labels, before any manual corrections.")

    st.subheader("3. Corrected AI output")
    corrections = engine.load_corrections()
    if corrections:
        log = pd.DataFrame([{"id": c["id"], "at": c["at"], "note": c["note"],
                             "ai": json.dumps(c["ai_labels"]), "corrected_to": json.dumps(c["fields"])}
                            for c in corrections.values()])
        log = log.merge(df[["id", "text"]], on="id", how="left")
        st.dataframe(log, hide_index=True, alt="Log of manual corrections")
        st.download_button("Download corrections log", engine.CORRECTIONS_PATH.read_bytes(), "corrections.jsonl")
    else:
        st.write("No corrections yet. Correct an AI label in **Evidence & corrections**.")

    st.subheader("4. AI instruction revision: v1 → v2")
    if engine.ANALYSIS_V1_PATH.exists():
        changes = engine.compare_versions(reviews, engine.load_analysis(engine.ANALYSIS_V1_PATH), engine.load_analysis())
        st.write("A review of v1 output found systematic errors: satisfaction read as intent to return, complaints "
                 "about *other* companies counted against UC, watching videos counted as repeat use, and InstaHelp "
                 "(outside the metric) not excluded. v2 added explicit rules and examples for each.")
        if changes.empty:
            st.caption("No comparable v2 results yet.")
        else:
            summary = (changes.assign(change=changes.v1.astype(str) + " → " + changes.v2.astype(str))
                       .groupby(["field", "change"]).size().rename("reviews").reset_index()
                       .sort_values("reviews", ascending=False))
            with st.container(horizontal=True):
                st.metric("Reviews re-analysed", f"{sum(1 for _ in engine.load_analysis()):,}", border=True)
                st.metric("Labels changed", f"{len(changes):,}", border=True)
            st.dataframe(summary, hide_index=True, alt="Label changes from v1 to v2")
            field = st.selectbox("Show changed reviews for", sorted(changes.field.unique()), key="v_field")
            st.dataframe(changes[changes.field == field][["v1", "v2", "source", "text", "url"]], hide_index=True,
                         alt="Reviews whose label changed", column_config={"url": link,
                         "text": st.column_config.TextColumn("review", width="large")})
            st.download_button("Download all v1 → v2 changes", engine.csv_bytes(changes), "v1_v2_changes.csv",
                               "text/csv")
    else:
        st.caption("Only one analysis run so far.")

    st.subheader("5. Quote verification")
    st.metric("Model quotes rejected as not found in the review", int(df_ai.dropped_quotes.sum()), border=True)
    st.caption("Any theme, alternative or trigger whose quote is not in the original text is dropped before counting.")

# ----------------------------------------------------------------------------------------
elif view == "Bias & limitations":
    d = engine.bias_diagnostics(df, reviews)
    st.subheader("How it works")
    st.markdown("""
1. **Collect** public data only: Google Play and App Store reviews (public endpoints), YouTube comments
   (official API), plus hand-collected Trustpilot, consumer-forum and Reddit excerpts. No logged-in Urban Company
   pages or app scraping. Phone numbers and emails are redacted before storage.
2. **Refresh** automatically every day: only new, unseen reviews are fetched and analysed.
3. **Analyse** each review with an LLM against a fixed codebook of 10 themes, plus service category, a repeat signal
   (returned / will return / won't return / stopped / unknown), workarounds (local provider, neighbour/family,
   WhatsApp, other app, DIY) and need triggers.
4. **Verify** every tag: the model must give a verbatim quote; tags whose quote isn't in the review are dropped.
5. **Compare** themes across return vs non-return signals, categories, ratings and sources, and score opportunities.
6. **Validate** against a hand-labelled golden set; reviewers can correct any AI label.
""")

    st.subheader("Bias 1: public reviews over-represent extreme experiences")
    with st.container(horizontal=True):
        st.metric("Reviews that are 1★ or 5★", f"{d['extreme_ratings_share']:.0%}", border=True)
        st.metric("Reviews that are 1★", f"{d['one_star_share']:.0%}", border=True)
        st.metric(f"Largest source ({d['largest_source']})", f"{d['largest_source_share']:.0%}", border=True)
    st.markdown("**Mitigation:** every star rating is weighted equally when counting themes (*share_balanced*). "
                "The table shows how much the raw, unweighted count would distort each theme.")
    st.dataframe(d["bias_shift"], hide_index=True, alt="Effect of rating bias per theme",
                 column_config={"share_raw": pct, "share_balanced": pct,
                                "bias_shift": st.column_config.NumberColumn("raw − balanced", format="percent")})
    st.bar_chart(reviews.rating.dropna().astype(int).value_counts().sort_index(), x_label="Star rating",
                 y_label="Reviews", alt="Star rating distribution of collected reviews")

    st.subheader("Bias 2: silent non-returners leave no trace")
    with st.container(horizontal=True):
        st.metric("Reviews with no stated repeat behaviour", f"{d['unknown_repeat_share']:.0%}", border=True)
        st.metric("Non-return signals that are 1–2★", f"{d['non_returners_low_rated']:.0%}", border=True)
    st.markdown("""
Customers who quietly never came back don't post, so public data cannot see them. Here "non-return signal" mostly means
an angry reviewer, so return vs non-return differences partly reflect satisfaction, not rebooking.
**Mitigation:** findings are treated as hypotheses. User interviews deliberately include people who did not book
again *even though nothing went wrong*, and people who did, across more than one category.
""")

    st.subheader("Other limitations")
    st.markdown(f"""
- **Stated intent is not the metric.** "Won't return" is an intention in a review, not a measured 90-day outcome.
  No review has dates for both bookings, so the 90-day window cannot be observed.
- **Category and city are often missing.** {d['unknown_category_share']:.0%} of relevant reviews have an unknown or
  "other" category; city, household type and acquisition channel are almost never stated.
- **Off-topic content.** {d['irrelevant_share']:.0%} of analysed items (mostly YouTube comments) were marked irrelevant.
- **Language and region.** Play Store reviews are fetched in English for India; Hindi/Hinglish is analysed but
  under-sampled.
- **AI errors.** Quote verification proves a quote exists, not that its interpretation is right. Accuracy is measured
  on the golden set (see **Validation**), and reviewers can correct labels.
- **Reddit and Trustpilot** block automated collection, so they are represented only by hand-added excerpts.
""")

# ----------------------------------------------------------------------------------------
elif view == "Export":
    st.write("Every table in the app, as files you can open in Excel or Google Sheets.")
    with st.container(border=True):
        st.download_button("Download everything (zip)", engine.export_bundle(df, reviews), "uc_discovery_results.zip",
                           "application/zip", type="primary", icon=":material/folder_zip:")
        st.caption("Analysed reviews, quotes, opportunity ranking, segment tables, workarounds, unmet needs, AI brief, "
                   "corrections and golden-set labels.")
    files = {
        "Analysed reviews (one row per review, with labels)": ("analysed_reviews.csv", engine.csv_bytes(engine.flat_reviews(df))),
        "Theme mentions with quotes": ("theme_mentions_with_quotes.csv", engine.csv_bytes(engine.mentions(df))),
        "Opportunity ranking": ("opportunity_ranking.csv", engine.csv_bytes(engine.opportunity_ranking(df))),
        "Themes by category": ("theme_by_category.csv", engine.breakdown(df, "category").to_csv().encode()),
        "Workarounds with quotes": ("workarounds.csv", engine.csv_bytes(engine.workaround_quotes(df, n=None))),
    }
    for label, (name, data) in files.items():
        st.download_button(label, data, name, "text/csv", icon=":material/download:")
    for label, path, mime in (("Unmet needs (JSON)", engine.NEEDS_PATH, "application/json"),
                              ("AI-written brief (Markdown)", engine.SUMMARY_PATH, "text/markdown"),
                              ("Corrections log", engine.CORRECTIONS_PATH, "application/x-ndjson"),
                              ("Golden-set labels", engine.GOLDEN_PATH, "text/csv")):
        if path.exists():
            st.download_button(label, path.read_bytes(), path.name, mime, icon=":material/download:")

# ----------------------------------------------------------------------------------------
elif view == "Try it":
    st.write("Paste a public review, Reddit comment or YouTube comment about booking a home service.")
    with st.form("try"):
        text = st.text_area("Review text", height=150,
                            placeholder="e.g. Got my AC serviced before summer. Worked fine for a week, then it "
                                        "started leaking again. Couldn't reach anyone, so I called our local guy.")
        submitted = st.form_submit_button("Analyse", type="primary")
    if submitted and text.strip():
        try:
            with st.spinner("Analysing…"):
                result = engine.analyze(engine.make_client(), [{"id": "live", "text": text}]).get("live")
        except Exception as e:
            st.error(f"Analysis failed ({type(e).__name__}). The AI service may be busy: try again in a minute.")
            result = None
        if result:
            with st.container(horizontal=True):
                st.metric("Category", result["category"], border=True)
                st.metric("Repeat signal", result["repeat_signal"], border=True)
                st.metric("Quotes rejected", result["dropped_quotes"], border=True)
            st.dataframe(pd.DataFrame(result["themes"], columns=["theme", "type", "quote"]),
                         hide_index=True, alt="Themes found")
            if result["alternatives"]:
                st.dataframe(pd.DataFrame(result["alternatives"]), hide_index=True, alt="Workarounds")
            if result["need_trigger"]:
                st.write(f"**Need trigger:** {result['need_trigger']['summary']} — “{result['need_trigger']['quote']}”")
            with st.expander("Raw model output (before quote verification)"):
                st.json(result["raw"])

# ----------------------------------------------------------------------------------------
elif view == "Add reviews":
    st.write("Reddit and Trustpilot block automated collection, so excerpts are added by hand: read the public "
             "page in your browser, paste relevant comments and the link. They are analysed straight away.")
    with st.form("add", clear_on_submit=True):
        with st.container(horizontal=True):
            source = st.selectbox("Source", ["reddit", "trustpilot", "consumer_forum", "twitter_x", "other"], key="add_source")
            rating = st.selectbox("Star rating (Trustpilot only)", [None, 1, 2, 3, 4, 5],
                                  format_func=lambda x: "none" if x is None else f"{x}★", key="add_rating")
            date = st.text_input("Post date (optional)", placeholder="2026-11-20", key="add_date")
        url = st.text_input("Link to the post or thread", placeholder="https://www.reddit.com/r/bangalore/comments/…", key="add_url")
        text = st.text_area("Excerpt(s): separate several comments from the same thread with a blank line", height=200, key="add_text")
        add = st.form_submit_button("Add and analyse", type="primary")
    if add:
        texts = [t for t in text.split("\n\n") if t.strip()]
        if not url.startswith("http") or not texts:
            st.error("Add a link starting with http and at least one excerpt.")
        else:
            ids = collect.add_manual(source, url, texts, date, rating)
            if not ids:
                st.warning("Nothing new added (excerpts under 40 characters or already in the dataset).")
            else:
                try:
                    with st.spinner(f"Analysing {len(ids)} excerpt(s)…"):
                        engine.run_all(ids=set(ids), pause=0, log=lambda *_: None)
                    st.success(f"Added and analysed {len(ids)} excerpt(s).")
                except Exception as e:
                    st.warning(f"Saved {len(ids)} excerpt(s); analysis will run later ({type(e).__name__}).")
                load.clear()
    manual = reviews[~reviews.source.isin(["play_store", "app_store", "youtube"])]
    st.caption(f"{len(manual)} hand-collected excerpts so far")
    st.dataframe(manual[["source", "date", "text", "url"]], hide_index=True, alt="Hand-collected excerpts",
                 column_config={"url": st.column_config.LinkColumn("link", display_text="open")})
