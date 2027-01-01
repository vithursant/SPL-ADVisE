import csv


class CSVLogger():
    """CSV log whose header lists the run configuration."""

    def __init__(self, filename, fieldnames, args=None):
        self.filename = filename
        self.csv_file = open(filename, 'w', newline='')

        # Write model configuration at top of csv
        writer = csv.writer(self.csv_file)
        if args is not None:
            for arg in vars(args):
                writer.writerow([arg, getattr(args, arg)])
            writer.writerow([''])

        self.writer = csv.DictWriter(self.csv_file, fieldnames=fieldnames)
        self.writer.writeheader()
        self.csv_file.flush()

    def writerow(self, row):
        self.writer.writerow(row)
        self.csv_file.flush()

    def close(self):
        self.csv_file.close()
