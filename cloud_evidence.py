from copy import deepcopy


def pick(data, keys):
    return {key: deepcopy(data[key]) for key in keys if key in data}


def analysis_summary(result):
    summary = pick(
        result,
        (
            "record_id",
            "created_at",
            "sample_id",
            "fold",
            "dataset_split",
            "true_class",
            "prediction",
            "predicted_probability",
            "visual_prediction",
            "visual_predicted_probability",
            "outcome_group",
            "probabilities",
            "comparison_class",
            "modality_contributions",
            "global_force_attributions",
            "gradcam",
            "limitations",
            "inference_mode",
            "model_label",
            "data_source",
            "upload_id",
            "deployment_policy",
        ),
    )
    if "pressure_attribution" in result:
        summary["pressure_attribution"] = pick(
            result["pressure_attribution"],
            (
                "steps",
                "completeness_residual",
                "expected_score_difference",
                "completeness_ok",
                "top_points",
                "baseline",
                "scope",
                "actual_pressure_margin",
                "reference_input_pressure_margin",
                "observed_fusion_margin",
                "reference_input_fusion_margin",
            ),
        )
    summary["local_visualizations_available"] = bool(result.get("files"))
    return summary


def tool_summary(name, result):
    if name in ("analyze_sample", "read_analysis", "analyze_upload"):
        return analysis_summary(result)
    if name == "list_samples":
        return pick(result, ("total", "samples"))
    if name == "recent_records":
        return [pick(row, ("record_id", "sample_id", "created_at")) for row in result]
    if name == "project_info":
        return pick(
            result,
            (
                "configuration",
                "sample_count",
                "classes",
                "inputs",
                "fold_policy",
                "dataset_policy",
                "limitations",
                "upload_modes",
                "upload_policy",
            ),
        )
    raise ValueError("Unknown tool summary type")
