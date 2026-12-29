# Public evidence

This copy has a separate digest. The private archive is retained unchanged. PROVENANCE.json lists both SHA-256 digests, the original lengths and hashes of the 34 source reports, and the source-to-renderer mapping. Source paths describe provenance and are not runtime dependencies.

* Local project and dataset roots in keys and text become {REPO} and {DATASETS}. Path separators in those path entries use forward slashes. Duplicate keys were rejected at parsing and after substitution.
* Eight administrative fields were removed from the preliminary audit (agent identifier, model, reasoning setting, model family, independence tag, tool name, internal trace and verdict identifiers). A ninth identity field was removed from the validation report. The Boolean checkpoint comparison flag was renamed to checkpoint_comparison_verified to keep its meaning without an actor label. The preliminary audit’s provisional status, warnings and negative evidence remain.
* Internal approval syntax is expressed as a one-time authorization requirement. Internal submission recommendations and workflow labels were trimmed from validation commentary. The scientific qualifications, alternative explanations, decision rules and unsuccessful contrasts are retained.
* The private and public JSON trees were compared after the stated edits. All 80,861 numeric and Boolean values, including their types and decimal representations, match in traversal order. Historical hashes refer to original files, not reconstructed public code.

The qualitative examples contain only replay and outcome metadata, including selected validation crop boxes. They do not include image pixels, full annotations or prediction exports. These cases were chosen after inspecting outcomes.
