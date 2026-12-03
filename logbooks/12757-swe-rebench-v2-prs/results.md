# Control outcomes by pull request

Each row had two empty-patch and two reference-fix runs. All 30 had rewards 0, 0 on the empty patch and 1, 1 on the fix. The reference exit column reports both full test-command exit codes. The shortlist adds a prompt and verifier review.

| PR | Named regression reproduced | Reference exits | Shortlisted |
| --- | --- | --- | --- |
| [xgcm/xgcm#270](https://github.com/xgcm/xgcm/pull/270) | Yes | 0, 0 |  |
| [xgcm/xgcm#368](https://github.com/xgcm/xgcm/pull/368) | No | 1, 1 |  |
| [xgcm/xgcm#441](https://github.com/xgcm/xgcm/pull/441) | No | 1, 1 |  |
| [xgcm/xgcm#218](https://github.com/xgcm/xgcm/pull/218) | Yes | 0, 0 |  |
| [xgcm/xgcm#456](https://github.com/xgcm/xgcm/pull/456) | Yes | 1, 1 | After SciPy setup repair |
| [xgcm/xgcm#385](https://github.com/xgcm/xgcm/pull/385) | Yes | 0, 0 |  |
| [xgcm/xgcm#418](https://github.com/xgcm/xgcm/pull/418) | No | 1, 1 |  |
| [xgcm/xgcm#354](https://github.com/xgcm/xgcm/pull/354) | Yes | 0, 0 |  |
| [xgcm/xgcm#383](https://github.com/xgcm/xgcm/pull/383) | Yes | 0, 0 |  |
| [xgcm/xgcm#362](https://github.com/xgcm/xgcm/pull/362) | No | 1, 1 |  |
| [astropy/specutils#1107](https://github.com/astropy/specutils/pull/1107) | Yes | 0, 0 |  |
| [astropy/specutils#1180](https://github.com/astropy/specutils/pull/1180) | Yes | 0, 0 |  |
| [astropy/specutils#1145](https://github.com/astropy/specutils/pull/1145) | Yes | 0, 0 |  |
| [astropy/specutils#1156](https://github.com/astropy/specutils/pull/1156) | Yes | 0, 0 |  |
| [astropy/specutils#1185](https://github.com/astropy/specutils/pull/1185) | Yes | 0, 0 | As supplied |
| [astropy/specutils#1184](https://github.com/astropy/specutils/pull/1184) | Yes | 1, 1 |  |
| [astropy/specutils#1113](https://github.com/astropy/specutils/pull/1113) | Yes | 0, 0 |  |
| [astropy/specutils#1152](https://github.com/astropy/specutils/pull/1152) | Yes | 0, 0 |  |
| [astropy/specutils#1104](https://github.com/astropy/specutils/pull/1104) | Yes | 0, 0 | As supplied |
| [astropy/specutils#1141](https://github.com/astropy/specutils/pull/1141) | Yes | 0, 0 | As supplied |
| [pysal/libpysal#742](https://github.com/pysal/libpysal/pull/742) | Yes | 0, 0 |  |
| [pysal/libpysal#640](https://github.com/pysal/libpysal/pull/640) | Yes | 0, 0 | As supplied |
| [pysal/libpysal#761](https://github.com/pysal/libpysal/pull/761) | No | 0, 0 |  |
| [pysal/libpysal#746](https://github.com/pysal/libpysal/pull/746) | Yes | 0, 0 |  |
| [pysal/libpysal#721](https://github.com/pysal/libpysal/pull/721) | Yes | 0, 0 |  |
| [pysal/libpysal#583](https://github.com/pysal/libpysal/pull/583) | Yes | 0, 0 |  |
| [pysal/libpysal#753](https://github.com/pysal/libpysal/pull/753) | Yes | 0, 0 |  |
| [pysal/libpysal#678](https://github.com/pysal/libpysal/pull/678) | Yes | 1, 1 |  |
| [pysal/libpysal#743](https://github.com/pysal/libpysal/pull/743) | Yes | 0, 0 |  |
| [pysal/libpysal#709](https://github.com/pysal/libpysal/pull/709) | Yes | 0, 0 | As supplied |

## Six staged native packages

The Harbor checksum identifies the native package used for the four qualifying controls. The xgcm checksum belongs to the separate setup repair. Atlas admission is pending.

| Upstream task | Native TaskSpec ID | Harbor checksum |
| --- | --- | --- |
| xgcm__xgcm-456 | `swe-rebench-v2-prs-1efc1d2a8817610986f47b313b686680b3a76fe558f8291b3088642ef47a9cc7` | `a652e511a9fe3919502b708d0235c09daa8450b3598cebbf5b5f3380a277c15d` |
| astropy__specutils-1185 | `swe-rebench-v2-prs-f54d3748607eaadfe962ac0cb20bfc820c9fcb46b212bd1051476364072a3d01` | `b3b7b53255f9308ab546529c92a1f8f53bbd64645ae0c533f186ab118ec6c58d` |
| astropy__specutils-1104 | `swe-rebench-v2-prs-be6aebc72abc5145262b2bcd741b0cb8e6a53bdfe9cb9776d30da9c047df7eea` | `d8eca9bc716c0e74d1d194522eb89f6006debeeb134ad87111acd3185ce10f29` |
| astropy__specutils-1141 | `swe-rebench-v2-prs-8004732e9c94432a09530b3e0e0ad845ccce484a59326c904b3228892d05e28a` | `cc2c40a8283b4d20f6dafa7a30efbdb21ade835667b954306259d04fdc0f6a28` |
| pysal__libpysal-640 | `swe-rebench-v2-prs-a573aed9509044d8690f0c5c9e0c98506a265c7246d1d3155f60782fe0d8d705` | `73da7cde327a96701567b0ad3de149950712835db0d93703e37f79d8b4c7635f` |
| pysal__libpysal-709 | `swe-rebench-v2-prs-a303823649749249b6fe3044caba9822819ccf088616c6ff8f50d2f620da0dc7` | `913deeb628b3878c0ab2285de14bd79fc08ddbc829364debb9bdc924a49d4ccd` |
