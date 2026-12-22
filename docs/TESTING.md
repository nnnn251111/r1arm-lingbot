# Standalone checks

```bash
python -m unittest discover -s tests -v
```

These checks use only the standard library. They validate the published recipe/entry-point boundaries, not model weights, GPU execution or physical results. See reports/PUBLICATION_CHECKS.md for scope.
