# Student Lookup filters

Select one or more risk levels to limit the Student ID dropdown. The profile is resolved from that same filtered set. Clearing all levels, or selecting levels with no matching rows, displays an informational message instead of attempting to index an empty result.

With the project dependencies installed, run from the repository root:

```bash
python -m unittest discover -s tests -p test_student_filters.py -v
```

Tests cover selection/profile consistency, multiple categories, empty/no-match selections and independence of the filtered dataframe. The UI control-flow test uses a Streamlit fixture and the actual lookup function without loading models; visual rendering needs a separate browser check.
