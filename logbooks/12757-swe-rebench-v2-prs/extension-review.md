# Prompt and test review of the two additional repositories

These judgments compare the supplied learner prompt to the named tests, hidden patch, and reference fix. The reviewer had access to the solution. The short list identifies behavioral tasks worth inspecting for curation, conditional on reproducible controls and clean reference commands. It gives a conservative count of candidates, rather than an estimate of training lift.

## astropy/specutils

| PR | What the task and tests establish | Disposition |
| --- | --- | --- |
| #1104 | Writes and reads a spectrum with different FITS mask types. The tests verify mask values, dtype, flux and spectral coordinates after the round trip. The prompt documents the int8 promotion. | Shortlist as guided FITS I/O. |
| #1107 | Synthetic SDSS-V products exercise format identification, shapes, units and errors. All 26 named tests cover new behavior. The supplied command exercises one new module and the row declares zero existing tests, although the prompt asks for compatibility with older SDSS loaders. | Retain for a targeted compatibility check or a narrower prompt. |
| #1113 | Round-trips primary and data-extension FITS headers. The same test contract also appears under #1145. Tests require `store_data_header`. This name appears in the separate interface field and is absent from the learner prompt. | Consider one copy with the public option name supplied. |
| #1141 | Fixed reference values and physical dimensions check flux integration and higher moments, including arrays. The prompt names the bin-width correction, leaving implementation and handling collections to the solver. | Shortlist as guided spectral analysis. |
| #1145 | Shares the base, setup, hidden tests and named regressions of #1113. Its prompt adds NumPy 2 copy semantics. The named regressions concern FITS headers. | Use #1113 as the starting point. |
| #1152 | Uses the same verifier as #1156. The named test calls the smoother on several dtypes. The prompt also asks for loader documentation and FITS changes. | Hold for prompt repair or deduplication. |
| #1156 | The regression checks that smoothing accepts several dtypes. It makes no assertion on smoothed flux values or units. | Consider as a narrow dtype compatibility exercise. |
| #1180 | The only named regression changes the expected fitted flux by roughly the fifth decimal place. The prompt gives both the old and replacement fitter names. | Low priority as a discriminating repair task. |
| #1184 | Compares conversions and flux values and checks velocity units and WCS metadata. The grader calls `with_spectral_axis_and_flux_units`. The separate interface field gives that name. The learner prompt only describes the operation. | Include the public signature before curation. |
| #1185 | Exercises automatic loader selection on SDSS-V files and checks the resulting header metadata, array shapes, units and warnings. The central behavior is visible through existing read APIs. | Shortlist for astronomical data handling. |

## pysal/libpysal

| PR | What the task and tests establish | Disposition |
| --- | --- | --- |
| #583 | Mocks a failure creating the data directory, then checks for a fallback under the OS temporary directory. The prompt also requires eliminating directory creation at import. | Add a check for the import-time side effect. |
| #640 | Requests the named public subgraph operation. The regression compares the returned adjacency against expected edges, node order and zero-weight self-loops for isolates. | Shortlist for graph behavior. |
| #678 | Compares generated Voronoi geometries and handles clipping options and invalid values. The task spans several APIs. The interface field names `voronoi_frames`. The learner prompt asks for a new public interface without naming that function. | Review signatures and deprecation coverage. |
| #709 | Uses a geometric invariant. The Gabriel and relative-neighborhood adjacency entries must be present with matching weights in a Delaunay graph. The prompt explains the ordering bug and the affected existing API. | Shortlist for graph construction. |
| #721 | The only added assertion checks the examples table has 99 rows and three columns. It does not identify the Chicago dataset or validate its contents. | Strengthen the verifier. |
| #742 | Tests compare known spatial statistics on a small graph. They also require a specific exported class and text/HTML representations. The prompt names the summary method but leaves the `GraphSummary` class name and formatting open. | Retain the arithmetic checks and clarify the public/format contract. |
| #743 | The named tests cover graph-to-weights round trips, isolate detection, removing zero entries and aggregation. The test patch also changes unrelated modules. | Inspect the scope and cost of the command before promotion. |
| #746 | The named regression checks the resulting labels when lagging a list on a custom-indexed graph. The prompt also requests behavior for explicitly labeled pandas inputs. | Add an explicit label-alignment test. |
| #753 | Tests check inclusion of first-order neighbors and optional asymmetry calculations. The task combines two behaviors and depends on exact summary formatting. | Consider splitting or clarifying the interface. |
| #761 | Supplies the formula for an exponential kernel. The test compares mean and maximum weight to expected values on a fixture. | Consider as a guided implementation. An elementwise comparison would strengthen it. |
