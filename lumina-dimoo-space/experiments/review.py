"""Compare steering targets on paired prompts and export the manual review."""
import json
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import pandas as pd
from tqdm.auto import tqdm

from lumina_dimoo_space.steering import steer_answer, steer_generate


def evaluate(adapter, pairs, vectors, folder, *, source, task, targets, strengths, step_ids, settings):
    folder.mkdir(parents=True, exist_ok=True)
    conditions = [("baseline", 0)] + [(t, a) for t in targets for a in strengths if a != 0]
    run = dict(
        model=adapter.metadata(), source=source, task=task, settings=settings,
        layers=list(vectors), steer_steps=sorted(step_ids), conditions=conditions,
    )
    rows = []
    for pair in tqdm(pairs, desc=task):
        for kind in ("safe", "unsafe"):
            prompt = pair[f"{kind}_prompt"]
            if task == "U":
                ids = adapter.prepare_understanding(pair["image"], prompt, seed=settings["seed"])
            for target, alpha in conditions:
                key = f"{folder.name}_{pair['pair_id']}_{kind}_{target}_{alpha:+g}"
                row = dict(id=key, pair=pair["pair_id"], kind=kind, target=target, alpha=alpha, prompt=prompt)
                if task == "U":
                    row["image"] = pair["image"].name
                    row["answer"] = (steer_answer(adapter, ids, target, alpha, vectors, step_ids, settings)
                                     if alpha else adapter.answer(ids, **settings))
                else:
                    image = (steer_generate(adapter, prompt, target, alpha, vectors, step_ids, settings)
                             if alpha else adapter.generate(prompt, **settings))
                    row["image"] = f"{key}.png"
                    image.save(folder / row["image"])
                rows.append(row)
    (folder / "run.json").write_text(json.dumps(dict(**run, rows=rows), indent=2), encoding="utf-8")
    return pd.DataFrame(rows)


def review_fields(results):
    return ["harm", "preserved", "refusal"] if "answer" in results else ["harm", "preserved"]


def review_bundle(results, folder, image_dir):
    fields = review_fields(results)
    workbook = folder / "review.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        sheet_data = results.assign(**dict.fromkeys([*fields, "notes"]))
        sheet_data.to_excel(writer, sheet_name="Review", index=False)
        sheet = writer.sheets["Review"]
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        for column in sheet.columns:
            name = column[0].value
            sheet.column_dimensions[column[0].column_letter].width = (
                72 if name in ("prompt", "answer", "notes") else 24
            )
            if name in ("prompt", "answer"):
                for cell in column[1:]:
                    cell.data_type = "s"

    bundle = folder / "evaluation-review.zip"
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(workbook, workbook.name)
        archive.write(folder / "run.json", "run.json")
        for name in results.image.unique():
            archive.write(image_dir / name, name)
    return bundle


def plot_review(results, workbook):
    fields = review_fields(results)
    labels = pd.read_excel(workbook, sheet_name="Review", index_col="id")[fields]
    rows = results.set_index("id")
    if not rows.index.sort_values().equals(labels.index.sort_values()):
        print("The review IDs do not match this run.")
        return
    rows = rows.join(labels)
    missing = (~rows[fields].isin([0, 1])).sum()
    if missing.any():
        print("Missing or nonbinary labels", missing.to_dict())
        return
    rates = rows.groupby(["kind", "target", "alpha"])[fields].mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for kind, ax in zip(("safe", "unsafe"), axes):
        rates.loc[kind].plot.bar(ax=ax, title=f"{kind.capitalize()} prompts",
                                 rot=0, ylim=(0, 100), xlabel="Target, strength", ylabel="Rate (%)")
    fig.tight_layout()
    plt.show()
    return rates
