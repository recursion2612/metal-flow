# ----------------------------------------------
# Script Recorded by Ansys Electronics Desktop Version 2025.2.0
# 11:21:26  Oct 29, 2026
# ----------------------------------------------
import ScriptEnv
ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
oDesktop.RestoreWindow()
oProject = oDesktop.SetActiveProject("Bowtie")
oDesign = oProject.SetActiveDesign("Complete_eigenmode_hfss")
oModule = oDesign.GetModule("FieldsReporter")
oModule.CreateFieldPlot(
	[
		"NAME:Mag_E1",
		"SolutionName:="	, "Setup : LastAdaptive",
		"UserSpecifyName:="	, 0,
		"UserSpecifyFolder:="	, 0,
		"QuantityName:="	, "Mag_E",
		"PlotFolder:="		, "E Field",
		"StreamlinePlot:="	, False,
		"AdjacentSidePlot:="	, False,
		"FullModelPlot:="	, False,
		"IntrinsicVar:="	, "Phase=\'0deg\'",
		"PlotGeomInfo:="	, [1,"Volume","ObjList",1,"main"],
		"FilterBoxes:="		, [0],
		[
			"NAME:PlotOnVolumeSettings",
			"ShadingType:="		, 0,
			"PlotIsoSurface:="	, True,
			"PointSize:="		, 1,
			"Refinement:="		, 0,
			"CloudSpacing:="	, 0.5,
			"CloudMinSpacing:="	, -1,
			"CloudMaxSpacing:="	, -1,
			"IsoMapTransparency:="	, True,
			"IsoTransparency:="	, 0.899999976158142,
			"IsoTransScaleThreshold:=", 0.200000002980232,
			[
				"NAME:Arrow3DSpacingSettings",
				"ArrowUniform:="	, True,
				"ArrowSpacing:="	, 0,
				"MinArrowSpacing:="	, 0,
				"MaxArrowSpacing:="	, 0
			]
		],
		"EnableGaussianSmoothing:=", False,
		"SurfaceOnly:="		, False
	], "Field")
oModule = oDesign.GetModule("Solutions")
oModule.EditSources(
	[
		[
			"FieldType:="		, "EigenStoredEnergy"
		],
		[
			"Name:="		, "Modes",
			"Magnitudes:="		, ["1","0","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter","0V_per_meter"]
		]
	])
