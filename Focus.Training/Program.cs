using Focus.Training.Commands;

// Uso (dalla radice del repository):
//   dotnet run --project Focus.Training -- data/comandi
// Scrive comandi_train.csv, comandi_val.csv, comandi_test.csv e comandi_report.txt.
var outDir = args.Length > 0 ? args[0] : Path.Combine("data", "comandi");
CommandDatasetGenerator.Generate(outDir);