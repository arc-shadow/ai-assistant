import pandas as pd
from pathlib import Path


class DataAnalyzer:
    """
    Pandas-based CSV analyser.

    Approach: All answers are computed dynamically from the DataFrame — never
    hardcoded. The LLM then narrates the computed result in natural language.
    This separation of computation (pandas) and narration (LLM) makes results
    verifiable and deterministic.
    """

    def __init__(self, csv_dir: Path):
        self.csv_dir = csv_dir
        self._dataframes: dict[str, pd.DataFrame] = {}
        self._load_all()

    def _load_all(self):
        for f in self.csv_dir.glob("*.csv"):
            try:
                self._dataframes[f.name] = pd.read_csv(f)
            except Exception:
                pass

    def get_dataframe(self, filename: str = None) -> pd.DataFrame | None:
        if filename:
            return self._dataframes.get(filename)
        if self._dataframes:
            return next(iter(self._dataframes.values()))
        return None

    def get_all_filenames(self) -> list[str]:
        return list(self._dataframes.keys())

    def compute(self, query: str) -> dict:
        """
        Route the query to the right computation and return a structured result
        that the LLM can then narrate.
        """
        df = self.get_dataframe()
        if df is None:
            return {"error": "No CSV data loaded", "result": None, "computation": None}

        q = query.lower()

        # Highest / maximum
        if any(w in q for w in ("highest", "maximum", "max", "most", "top branch", "best")):
            for col in df.select_dtypes(include="number").columns:
                if any(w in q for w in (col.lower(), col.lower().replace("_", " "))):
                    row = df.loc[df[col].idxmax()]
                    return {
                        "result": row.to_dict(),
                        "computation": f"argmax({col})",
                        "answer_type": "single_row",
                        "column": col,
                    }
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if num_cols:
                col = num_cols[0]
                row = df.loc[df[col].idxmax()]
                return {
                    "result": row.to_dict(),
                    "computation": f"argmax({col})",
                    "answer_type": "single_row",
                    "column": col,
                }

        # Lowest / minimum
        if any(w in q for w in ("lowest", "minimum", "min", "least", "worst")):
            for col in df.select_dtypes(include="number").columns:
                if any(w in q for w in (col.lower(), col.lower().replace("_", " "))):
                    row = df.loc[df[col].idxmin()]
                    return {
                        "result": row.to_dict(),
                        "computation": f"argmin({col})",
                        "answer_type": "single_row",
                        "column": col,
                    }
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if num_cols:
                col = num_cols[0]
                row = df.loc[df[col].idxmin()]
                return {
                    "result": row.to_dict(),
                    "computation": f"argmin({col})",
                    "answer_type": "single_row",
                    "column": col,
                }

        # Average / mean
        if any(w in q for w in ("average", "mean", "avg")):
            for col in df.select_dtypes(include="number").columns:
                if any(w in q for w in (col.lower(), col.lower().replace("_", " "))):
                    avg = df[col].mean()
                    return {
                        "result": {col: round(avg, 2)},
                        "computation": f"mean({col})",
                        "answer_type": "aggregate",
                        "column": col,
                    }
            averages = {col: round(df[col].mean(), 2) for col in df.select_dtypes(include="number").columns}
            return {
                "result": averages,
                "computation": "mean(all numeric columns)",
                "answer_type": "aggregate",
            }

        # Total / sum
        if any(w in q for w in ("total", "sum", "aggregate")):
            for col in df.select_dtypes(include="number").columns:
                if any(w in q for w in (col.lower(), col.lower().replace("_", " "))):
                    total = df[col].sum()
                    return {
                        "result": {col: round(total, 2)},
                        "computation": f"sum({col})",
                        "answer_type": "aggregate",
                        "column": col,
                    }

        # Top N
        import re
        top_match = re.search(r"top[\s-]?(\d+)", q)
        if top_match:
            n = int(top_match.group(1))
            for col in df.select_dtypes(include="number").columns:
                if any(w in q for w in (col.lower(), col.lower().replace("_", " "))):
                    keep = [c for c in df.columns if c in df.select_dtypes(include="object").columns or c == col]
                    top_n = df.nlargest(n, col)[keep].to_dict(orient="records")
                    return {
                        "result": top_n,
                        "computation": f"nlargest({n}, {col})",
                        "answer_type": "ranked_list",
                        "column": col,
                    }
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if num_cols:
                col = num_cols[0]
                id_col = df.select_dtypes(include="object").columns[0] if len(df.select_dtypes(include="object").columns) > 0 else None
                cols = ([id_col] if id_col else []) + [col]
                top_n = df.nlargest(n, col)[cols].to_dict(orient="records")
                return {
                    "result": top_n,
                    "computation": f"nlargest({n}, {col})",
                    "answer_type": "ranked_list",
                    "column": col,
                }

        # Count / how many
        if any(w in q for w in ("how many", "count", "number of", "total records")):
            return {
                "result": {"count": len(df), "columns": list(df.columns)},
                "computation": "len(df)",
                "answer_type": "count",
            }

        # Compare / region
        if any(w in q for w in ("region", "compare", "vs", "versus", "breakdown")):
            cat_cols = df.select_dtypes(include="object").columns.tolist()
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if cat_cols and num_cols:
                group_col = cat_cols[0]
                for cc in cat_cols:
                    if any(w in q for w in (cc.lower(),)):
                        group_col = cc
                        break
                agg = df.groupby(group_col)[num_cols[:3]].sum().round(2).to_dict(orient="index")
                return {
                    "result": agg,
                    "computation": f"groupby({group_col}).sum()",
                    "answer_type": "grouped",
                }

        # Default: summary statistics
        summary = df.describe().round(2).to_dict()
        return {
            "result": summary,
            "computation": "describe()",
            "answer_type": "summary",
            "row_count": len(df),
        }

    def get_preview(self, n: int = 5) -> pd.DataFrame | None:
        df = self.get_dataframe()
        return df.head(n) if df is not None else None

    def format_for_llm(self, computation_result: dict) -> str:
        """Format computation result as a readable string for the LLM prompt."""
        lines = [f"Computation: {computation_result.get('computation', 'N/A')}"]
        result = computation_result.get("result")
        if isinstance(result, dict):
            for k, v in result.items():
                lines.append(f"  {k}: {v}")
        elif isinstance(result, list):
            for i, row in enumerate(result, 1):
                lines.append(f"  #{i}: " + ", ".join(f"{k}={v}" for k, v in row.items()))
        else:
            lines.append(f"  {result}")
        return "\n".join(lines)
